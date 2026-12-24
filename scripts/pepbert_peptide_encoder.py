"""Frozen PepBERT-large-UniParc Peptide Encoder + Stable InfoNCE for MS2 De Novo Sequencing."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from instanovo.utils.residues import ResidueSet


class AttentionPool(nn.Module):
    def __init__(self, dim_in: int, dim_out: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim_in)
        self.attn = nn.Linear(dim_in, 1)
        self.proj = nn.Sequential(
            nn.Linear(dim_in, dim_out),
            nn.GELU(),
            nn.Linear(dim_out, dim_out),
        )

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm(x)
        scores = self.attn(h).squeeze(-1)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask, float("-inf"))
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)
        return F.normalize(self.proj(pooled), dim=-1)


class PepBERTPeptideEncoder(nn.Module):
    """Frozen PepBERT-large-UniParc (d=320) + zero-init PTM residual + trainable 320->768 projection."""

    def __init__(
        self,
        residue_set: ResidueSet,
        weight_dir: str = "/data1/xiahy/InstaNovo/pepBERT/weights/PepBERT-large-UniParc",
        dim_out: int = 768,
    ) -> None:
        super().__init__()
        self.vocab_size = len(residue_set)

        def load_mod(path: str, name: str):
            spec = importlib.util.spec_from_file_location(name, path)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m

        model_mod = load_mod(os.path.join(weight_dir, "model.py"), "pepbert_model")
        config_mod = load_mod(os.path.join(weight_dir, "config.py"), "pepbert_config")
        cfg = config_mod.get_config()
        vocab = json.load(open(os.path.join(weight_dir, "tokenizer.json")))["model"]["vocab"]

        pepbert = model_mod.build_transformer(
            src_vocab_size=len(vocab),
            src_seq_len=cfg["seq_len"],
            d_model=cfg["d_model"],
        )
        pts = list(Path(weight_dir).glob("*.pt"))
        assert pts, f"No .pt found in {weight_dir}"
        state = torch.load(pts[0], map_location="cpu", weights_only=False)
        pepbert.load_state_dict(state["model_state_dict"])
        for p in pepbert.parameters():
            p.requires_grad = False
        pepbert.eval()
        self.pepbert = pepbert
        self.d_pep = int(cfg["d_model"])  # 320

        self.pep_sos_id = int(vocab["[SOS]"])
        self.pep_eos_id = int(vocab["[EOS]"])
        self.pep_pad_id = int(vocab["[PAD]"])
        self.pep_unk_id = int(vocab["[UNK]"])

        # Map InstaNovo vocab indices -> PepBERT vocab indices
        tok_map = torch.full((self.vocab_size,), self.pep_pad_id, dtype=torch.long)
        for idx, res in residue_set.index_to_residue.items():
            if idx <= 2 or res.startswith("["):
                tok_map[idx] = self.pep_unk_id if res.startswith("[") else self.pep_pad_id
            else:
                aa = res[0]
                tok_map[idx] = int(vocab.get(aa, self.pep_unk_id))
        self.register_buffer("tok_map", tok_map, persistent=False)

        # I/L equivalence map for false-negative masking
        il_map = torch.arange(self.vocab_size, dtype=torch.long)
        if "I" in residue_set.residue_to_index and "L" in residue_set.residue_to_index:
            il_map[int(residue_set.residue_to_index["I"])] = int(residue_set.residue_to_index["L"])
        self.register_buffer("il_map", il_map, persistent=False)

        # Zero-init PTM residual so canonical PepBERT representation is preserved at init
        self.ptm_embed = nn.Embedding(self.vocab_size, self.d_pep, padding_idx=0)
        nn.init.zeros_(self.ptm_embed.weight)

        self.pool = AttentionPool(self.d_pep, dim_out)

    def train(self, mode: bool = True):
        super().train(mode)
        self.pepbert.eval()  # keep PepBERT strictly frozen in eval mode
        return self

    def compute_il_hashes(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        norm_tok = self.il_map[tokens]
        B, L = norm_tok.shape
        pos_mask = torch.arange(L, device=tokens.device)[None, :] < lengths[:, None]
        norm_tok = torch.where(pos_mask, norm_tok, torch.zeros_like(norm_tok))
        powers = torch.arange(1, L + 1, device=tokens.device, dtype=torch.int64) * 1315423911
        return (norm_tok.to(torch.int64) * powers[None, :]).sum(dim=1)

    @torch.no_grad()
    def generate_hard_negatives(self, tokens: torch.Tensor, lengths: torch.Tensor, num_neg: int = 2) -> torch.Tensor:
        B, L = tokens.shape
        out = tokens.unsqueeze(1).repeat(1, num_neg, 1)
        norm_tok = self.il_map[tokens]
        for b in range(B):
            n = int(lengths[b].item())
            if n < 2:
                continue
            pos_cands = [p for p in range(n - 1) if norm_tok[b, p] != norm_tok[b, p + 1]]
            if pos_cands:
                p = pos_cands[int(torch.randint(len(pos_cands), (1,)).item())]
                out[b, 0, p], out[b, 0, p + 1] = tokens[b, p + 1], tokens[b, p]
            if num_neg > 1:
                if n >= 3:
                    span = min(4, n)
                    start = int(torch.randint(0, n - span + 1, (1,)).item())
                    out[b, 1, start : start + span] = torch.flip(tokens[b, start : start + span], dims=[0])
                    if torch.equal(self.il_map[out[b, 1, :n]], norm_tok[b, :n]) and pos_cands:
                        p = pos_cands[-1]
                        out[b, 1, p], out[b, 1, p + 1] = tokens[b, p + 1], tokens[b, p]
                elif pos_cands:
                    p = pos_cands[0]
                    out[b, 1, p], out[b, 1, p + 1] = tokens[b, p + 1], tokens[b, p]
        return out

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Encode InstaNovo token sequences -> L2-normalized z_pep (B, 768)."""
        B, L = tokens.shape
        device = tokens.device
        pos = torch.arange(L, device=device)[None, :]
        pad_mask = pos >= lengths[:, None]  # (B, L)

        # Build [SOS] + mapped tokens + [EOS] padded to L+2
        pep_ids = torch.full((B, L + 2), self.pep_pad_id, dtype=torch.long, device=device)
        pep_ids[:, 0] = self.pep_sos_id
        mapped = self.tok_map[tokens]
        mapped = torch.where(pad_mask, torch.full_like(mapped, self.pep_pad_id), mapped)
        pep_ids[:, 1 : L + 1] = mapped
        pep_ids[torch.arange(B, device=device), lengths.clamp(max=L) + 1] = self.pep_eos_id

        attn_mask = (pep_ids != self.pep_pad_id).long().unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L+2)
        with torch.no_grad():
            enc = self.pepbert.encode(pep_ids, attn_mask)[:, 1 : L + 1, :]  # (B, L, 320)

        h = enc + self.ptm_embed(tokens)
        return self.pool(h, pad_mask)


class StableHardInfoNCE(nn.Module):
    """Fixed-temperature (tau=0.07) debiased InfoNCE with zero-mass-diff hard negatives."""

    def __init__(self, tau: float = 0.07) -> None:
        super().__init__()
        self.scale = 1.0 / tau

    def forward(
        self,
        z_spec: torch.Tensor,
        z_pep_pos: torch.Tensor,
        z_pep_syn: torch.Tensor,
        il_hashes: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B = z_spec.shape[0]
        # S->P: positives + in-batch negatives (I/L masked) + synthetic hard negatives
        sim_bb = self.scale * (z_spec @ z_pep_pos.t())  # (B, B)
        fn_mask = (il_hashes[:, None] == il_hashes[None, :]) & (~torch.eye(B, dtype=torch.bool, device=z_spec.device))
        sim_bb_masked = sim_bb.masked_fill(fn_mask, -1e4)

        sim_syn = self.scale * torch.bmm(z_pep_syn, z_spec.unsqueeze(-1)).squeeze(-1)  # (B, K)
        logits_s2p = torch.cat([sim_bb_masked, sim_syn], dim=1)
        labels_diag = torch.arange(B, dtype=torch.long, device=z_spec.device)
        loss_s2p = F.cross_entropy(logits_s2p, labels_diag)

        # P->S: symmetric in-batch
        sim_p2s = sim_bb.t().masked_fill(fn_mask, -1e4)
        loss_p2s = F.cross_entropy(sim_p2s, labels_diag)

        loss = 0.5 * (loss_s2p + loss_p2s)
        with torch.no_grad():
            pos_sim = torch.diag(sim_bb).unsqueeze(1)
            hard_acc = float((pos_sim > sim_syn.max(dim=1, keepdim=True).values).float().mean().item())
            batch_acc = float((sim_bb_masked.argmax(dim=1) == labels_diag).float().mean().item())
        return loss, {"hard_acc": hard_acc, "batch_acc": batch_acc}
