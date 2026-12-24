"""Shared ESM-2 35M PTM-Aware Peptide Encoder, Draft Corrupter, and PLL Scorer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import esm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from instanovo.utils.residues import ResidueSet
from pepbert_peptide_encoder import AttentionPool, StableHardInfoNCE

DEFAULT_ESM35M_DIR = Path(
    "/data1/xiahy/InstaNovo/MS_Peptide_Foundation/checkpoints/stage1/esm2_t12_35M_UR50D_ptm_ft"
)

# Exact mapping from InstaNovo UNIMOD tokens to Stage-1 ESM-2 35M PTM vocab tokens
UNIMOD_TO_ESM: Dict[str, str] = {
    "C[UNIMOD:4]": "C+57.021",
    "M[UNIMOD:35]": "M+15.995",
    "N[UNIMOD:7]": "N+0.984",
    "Q[UNIMOD:7]": "Q+0.984",
    "[UNIMOD:1]": "+42.011",
    "[UNIMOD:5]": "+43.006",
    "[UNIMOD:385]": "-17.027",
    "I": "L",  # Stage-1 PTM FT merged I/L -> L
    "R[UNIMOD:7]": "R",
    "P[UNIMOD:35]": "P",
    "S[UNIMOD:21]": "S",
    "T[UNIMOD:21]": "T",
    "Y[UNIMOD:21]": "Y",
}


def load_esm2_35m_ptm(ckpt_dir: str | Path = DEFAULT_ESM35M_DIR):
    """Load official fair-esm ESM-2 35M expanded and fine-tuned on 31.5M PTM peptides."""
    ckpt_dir = Path(ckpt_dir)
    vocab: Dict[str, int] = json.loads((ckpt_dir / "vocab.json").read_text())
    model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()

    new_v = len(vocab)
    d_model = model.embed_tokens.weight.shape[1]
    new_emb = nn.Embedding(new_v, d_model, padding_idx=alphabet.padding_idx)
    new_b = nn.Parameter(torch.zeros(new_v))
    model.embed_tokens = new_emb
    model.lm_head.weight = model.embed_tokens.weight
    model.lm_head.bias = new_b
    model.alphabet_size = new_v

    sd = torch.load(ckpt_dir / "model_best.ckpt", map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"])
    return model, alphabet, vocab


class ESM2PTMPeptideEncoder(nn.Module):
    """ESM-2 35M PTM encoder producing both token-level representations and pooled z_pep."""

    def __init__(
        self,
        residue_set: ResidueSet,
        ckpt_dir: str | Path = DEFAULT_ESM35M_DIR,
        dim_out: int = 768,
        unfreeze_last_n: int = 2,
    ) -> None:
        super().__init__()
        self.residue_set = residue_set
        self.vocab_size = len(residue_set)

        esm_model, alphabet, vocab = load_esm2_35m_ptm(ckpt_dir)
        self.esm = esm_model
        self.esm_vocab = vocab
        self.d_esm = int(esm_model.embed_tokens.weight.shape[1])  # 480
        self.last_layer = int(esm_model.num_layers)  # 12
        self.esm_cls_id = int(vocab["<cls>"])
        self.esm_pad_id = int(vocab["<pad>"])
        self.esm_eos_id = int(vocab["<eos>"])
        self.esm_unk_id = int(vocab["<unk>"])
        self.esm_mask_id = int(vocab["<mask>"])

        # Freeze all ESM params, then unfreeze top N layers if requested
        for p in self.esm.parameters():
            p.requires_grad = False
        if unfreeze_last_n > 0:
            start_l = max(0, self.last_layer - unfreeze_last_n)
            for idx in range(start_l, self.last_layer):
                for p in self.esm.layers[idx].parameters():
                    p.requires_grad = True
            for p in self.esm.emb_layer_norm_after.parameters():
                p.requires_grad = True

        # Map InstaNovo residue indices -> ESM PTM vocab indices
        tok_map = torch.full((self.vocab_size,), self.esm_pad_id, dtype=torch.long)
        rare_mask = torch.zeros((self.vocab_size,), dtype=torch.bool)
        for idx, res in residue_set.index_to_residue.items():
            if idx <= 2 or res in residue_set.special_tokens:
                tok_map[idx] = self.esm_unk_id if res.startswith("[") else self.esm_pad_id
            else:
                esm_tok = UNIMOD_TO_ESM.get(res, res)
                tok_map[idx] = int(vocab.get(esm_tok, vocab.get(res[0], self.esm_unk_id)))
                if res in ("R[UNIMOD:7]", "P[UNIMOD:35]", "S[UNIMOD:21]", "T[UNIMOD:21]", "Y[UNIMOD:21]"):
                    rare_mask[idx] = True
        self.register_buffer("tok_map", tok_map, persistent=False)
        self.register_buffer("rare_mask", rare_mask, persistent=False)

        # I/L equivalence map for false-negative InfoNCE masking
        il_map = torch.arange(self.vocab_size, dtype=torch.long)
        if "I" in residue_set.residue_to_index and "L" in residue_set.residue_to_index:
            il_map[int(residue_set.residue_to_index["I"])] = int(residue_set.residue_to_index["L"])
        self.register_buffer("il_map", il_map, persistent=False)

        # Standard AA ids and common mass-equivalent swaps for realistic draft corruption
        self.aa_ids: List[int] = [
            idx
            for idx, res in residue_set.index_to_residue.items()
            if idx > 2 and res not in residue_set.special_tokens
        ]
        self.sub_pairs: List[Tuple[int, int]] = []
        r2i = residue_set.residue_to_index
        for a, b in [("M", "M[UNIMOD:35]"), ("N", "N[UNIMOD:7]"), ("Q", "Q[UNIMOD:7]"), ("D", "N[UNIMOD:7]"), ("E", "Q[UNIMOD:7]"), ("Q", "K")]:
            if a in r2i and b in r2i:
                self.sub_pairs.append((int(r2i[a]), int(r2i[b])))

        # Zero-init residual for rare PTMs not in Stage-1 vocab
        self.rare_ptm_embed = nn.Embedding(self.vocab_size, self.d_esm, padding_idx=0)
        nn.init.zeros_(self.rare_ptm_embed.weight)

        # Token-level projection (480 -> 768) and global pooling (480 -> 768)
        self.tok_proj = nn.Sequential(
            nn.LayerNorm(self.d_esm),
            nn.Linear(self.d_esm, dim_out),
            nn.GELU(),
            nn.Linear(dim_out, dim_out),
        )
        self.pool = AttentionPool(self.d_esm, dim_out)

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

    @torch.no_grad()
    def make_noisy_drafts(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        mask_prob: float = 0.18,
        sub_prob: float = 0.12,
        swap_prob: float = 0.25,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create non-leaky realistic peptide drafts with mandatory mask/edit noise.

        Returns (draft_esm_ids, esm_pad_mask) ready for ESM-2 forward.
        Note: Ground-truth exact tokens are never passed uncorrupted at every position.
        """
        B, L = tokens.shape
        device = tokens.device
        pos = torch.arange(L, device=device)[None, :]
        pad_mask = pos >= lengths[:, None]

        # Start from mapped ESM token IDs
        esm_ids = self.tok_map[tokens].clone()
        # Apply mass-like/random substitutions and dipeptide swaps on CPU/GPU cleanly
        for b in range(B):
            n = int(lengths[b].item())
            if n == 0:
                continue
            # Ensure at least one position is masked/perturbed so draft never leaks full GT
            forced_pos = int(torch.randint(0, n, (1,), device=device).item())
            if n >= 2 and float(torch.rand(1, device=device).item()) < swap_prob:
                p = int(torch.randint(0, n - 1, (1,), device=device).item())
                esm_ids[b, p], esm_ids[b, p + 1] = esm_ids[b, p + 1].clone(), esm_ids[b, p].clone()

            rand_u = torch.rand(n, device=device)
            m_mask = rand_u < mask_prob
            m_mask[forced_pos] = True
            esm_ids[b, :n][m_mask] = self.esm_mask_id

            s_mask = (rand_u >= mask_prob) & (rand_u < mask_prob + sub_prob) & (~m_mask)
            if s_mask.any():
                # Sample from standard ESM AA/PTM range (indices 4..23, 33..40)
                pool = torch.tensor(list(range(4, 24)) + list(range(33, len(self.esm_vocab))), device=device, dtype=torch.long)
                r_idx = torch.randint(0, len(pool), (int(s_mask.sum().item()),), device=device)
                esm_ids[b, :n][s_mask] = pool[r_idx]

        esm_ids = torch.where(pad_mask, torch.full_like(esm_ids, self.esm_pad_id), esm_ids)
        full_ids = torch.full((B, L + 2), self.esm_pad_id, dtype=torch.long, device=device)
        full_ids[:, 0] = self.esm_cls_id
        full_ids[:, 1 : L + 1] = esm_ids
        full_ids[torch.arange(B, device=device), lengths.clamp(max=L) + 1] = self.esm_eos_id
        return full_ids, pad_mask

    def encode_esm_ids(self, full_ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """Run ESM-2 35M on [CLS]+tokens+[EOS] and project token features -> (B, L, 768)."""
        L = pad_mask.shape[1]
        out = self.esm(full_ids, repr_layers=[self.last_layer], return_contacts=False)
        h = out["representations"][self.last_layer][:, 1 : L + 1, :]
        return self.tok_proj(h)

    def encode_with_tokens(
        self, tokens: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode clean/draft InstaNovo token IDs -> (tok_repr_768, pad_mask, z_pep_768)."""
        B, L = tokens.shape
        device = tokens.device
        pos = torch.arange(L, device=device)[None, :]
        pad_mask = pos >= lengths[:, None]

        full_ids = torch.full((B, L + 2), self.esm_pad_id, dtype=torch.long, device=device)
        full_ids[:, 0] = self.esm_cls_id
        mapped = self.tok_map[tokens]
        mapped = torch.where(pad_mask, torch.full_like(mapped, self.esm_pad_id), mapped)
        full_ids[:, 1 : L + 1] = mapped
        full_ids[torch.arange(B, device=device), lengths.clamp(max=L) + 1] = self.esm_eos_id

        out = self.esm(full_ids, repr_layers=[self.last_layer], return_contacts=False)
        h = out["representations"][self.last_layer][:, 1 : L + 1, :]
        # Only add rare_ptm_embed where token is an unmapped rare PTM
        rare_res = torch.where(self.rare_mask[tokens].unsqueeze(-1), self.rare_ptm_embed(tokens), torch.zeros_like(h))
        h = h + rare_res
        return self.tok_proj(h), pad_mask, self.pool(h, pad_mask)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        _, _, z_pep = self.encode_with_tokens(tokens, lengths)
        return z_pep

    @torch.no_grad()
    def score_sequences_pll(
        self,
        seqs_tokens: Sequence[List[str]],
        batch_size: int = 512,
    ) -> Dict[Tuple[str, ...], Tuple[float, float, float]]:
        """Compute PTM-aware (sum_pll, mean_pll, min_pll) for unique UNIMOD token sequences."""
        self.esm.eval()
        device = self.tok_map.device
        uniq = list({tuple(s) for s in seqs_tokens if len(s) > 0})
        results: Dict[Tuple[str, ...], Tuple[float, float, float]] = {(): (-1e4, -1e4, -1e4)}

        all_inputs: List[List[int]] = []
        all_pos: List[int] = []
        all_targs: List[int] = []
        all_seq_idx: List[int] = []

        for idx, seq_t in enumerate(uniq):
            esm_toks = [
                self.esm_vocab.get(UNIMOD_TO_ESM.get(t, t), self.esm_vocab.get(t[0], self.esm_unk_id))
                for t in seq_t
            ]
            ids = [self.esm_cls_id] + esm_toks + [self.esm_eos_id]
            for p in range(1, len(ids) - 1):
                masked = ids.copy()
                masked[p] = self.esm_mask_id
                all_inputs.append(masked)
                all_pos.append(p)
                all_targs.append(ids[p])
                all_seq_idx.append(idx)

        sum_ll = np.zeros(len(uniq), dtype=np.float64)
        min_ll = np.full(len(uniq), 1e9, dtype=np.float64)
        counts = np.array([len(s) for s in uniq], dtype=np.float64)

        n_tot = len(all_inputs)
        for start in range(0, n_tot, batch_size):
            end = min(n_tot, start + batch_size)
            chunk = all_inputs[start:end]
            max_l = max(len(x) for x in chunk)
            x = torch.full((end - start, max_l), self.esm_pad_id, dtype=torch.long, device=device)
            for bi, seq_ids in enumerate(chunk):
                x[bi, : len(seq_ids)] = torch.tensor(seq_ids, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.esm(x)["logits"].float()
            b_idx = torch.arange(end - start, device=device)
            pos_t = torch.tensor(all_pos[start:end], dtype=torch.long, device=device)
            targ_t = torch.tensor(all_targs[start:end], dtype=torch.long, device=device)
            lp = torch.log_softmax(logits[b_idx, pos_t, :], dim=-1)
            tok_ll = lp[b_idx, targ_t].cpu().numpy()

            for k, s_idx in enumerate(all_seq_idx[start:end]):
                v = float(tok_ll[k])
                sum_ll[s_idx] += v
                if v < min_ll[s_idx]:
                    min_ll[s_idx] = v

        for idx, seq_t in enumerate(uniq):
            results[seq_t] = (
                float(sum_ll[idx]),
                float(sum_ll[idx] / max(1.0, counts[idx])),
                float(min_ll[idx] if min_ll[idx] < 1e8 else -1e4),
            )
        return results
