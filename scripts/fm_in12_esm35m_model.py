"""FM + InstaNovo 1.2 (AR) + Two-Pass ESM-2 35M PTM Gated Cross-Attention & Mass-Aware Prefix."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from esm2_ptm_bridge import DEFAULT_ESM35M_DIR, ESM2PTMPeptideEncoder, AttentionPool, StableHardInfoNCE
from instanovo.inference.interfaces import Decodable
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.model import DownstreamDeNovo

H2O_MASS = 18.010565
MAX_DRAFT_LEN = 40


class FourierMassEncoder(nn.Module):
    def __init__(self, dim_model: int = 128, min_val: float = 0.01, max_val: float = 10000.0) -> None:
        super().__init__()
        n_sin = dim_model // 2
        n_cos = dim_model - n_sin
        self.register_buffer(
            "sin_term", torch.logspace(torch.log10(torch.tensor(min_val)), torch.log10(torch.tensor(max_val)), n_sin)
        )
        self.register_buffer(
            "cos_term", torch.logspace(torch.log10(torch.tensor(min_val)), torch.log10(torch.tensor(max_val)), n_cos)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.sin(x * self.sin_term), torch.cos(x * self.cos_term)], dim=-1)


class ZeroGatedESMXAttnBlock(nn.Module):
    """Flamingo/CrossNovo-style zero-initialized gated cross-attention into ESM-2 35M tokens."""

    def __init__(self, dim_model: int = 768, n_head: int = 12, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim_model)
        self.norm_kv = nn.LayerNorm(dim_model)
        self.xattn = nn.MultiheadAttention(dim_model, n_head, dropout=dropout, batch_first=True)
        self.gate_attn = nn.Parameter(torch.zeros(1))

        self.norm_ffn = nn.LayerNorm(dim_model)
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_model * 2, dim_model),
            nn.Dropout(dropout),
        )
        self.gate_ffn = nn.Parameter(torch.zeros(1))

    def forward(
        self, h: torch.Tensor, esm_mem: torch.Tensor, esm_pad_mask: torch.Tensor
    ) -> torch.Tensor:
        # Guard against fully-padded rows in MHA
        safe_mask = esm_pad_mask.clone()
        if safe_mask.all(dim=-1).any():
            safe_mask[:, 0] = False
        q = self.norm_q(h)
        kv = self.norm_kv(esm_mem)
        attn_out, _ = self.xattn(q, kv, kv, key_padding_mask=safe_mask, need_weights=False)
        h = h + torch.tanh(self.gate_attn) * attn_out
        h = h + torch.tanh(self.gate_ffn) * self.ffn(self.norm_ffn(h))
        return h


class FMIn12ESM35M(nn.Module, Decodable):
    """DownstreamDeNovo (FM + IN1.2 AR) + Two-Pass ESM-2 35M PTM Gated Cross-Attn + Mass Prefix."""

    def __init__(
        self,
        residue_set: ResidueSet,
        foundation_checkpoint: Optional[str] = None,
        ar_warmstart_ckpt: Optional[str] = None,
        esm_ckpt_dir: str = str(DEFAULT_ESM35M_DIR),
        unfreeze_esm_layers: int = 2,
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        encoder_layers: int = 12,
        decoder_layers: int = 9,
        n_esm_gated_layers: int = 3,
        dropout: float = 0.1,
        max_mz: float = 2500.0,
        min_mz: float = 50.0,
        max_charge: int = 10,
    ) -> None:
        super().__init__()
        self._residue_set = residue_set
        self.vocab_size = len(residue_set)
        self.decoder_layers = decoder_layers
        self.n_esm_gated_layers = n_esm_gated_layers

        fm_cfg = {
            "peak_encoder": {
                "type": "multiscale",
                "config": {
                    "dropout": dropout,
                    "num_freqs": 192,
                    "strategy": "voronov_et_al",
                    "trainable_fourier": True,
                },
            },
            "architecture": {
                "positional_encoding": {"type": "none", "config": {}},
                "relative_bias": {"type": "none", "config": {}},
                "attention": {"backend": "flash", "config": {"verbose": False}},
            },
            "ion_ladder": {"enabled": False},
            "meta_token": {"enabled": False},
        }
        self.base = DownstreamDeNovo(
            residue_set=residue_set,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            dropout=dropout,
            use_flash_attention=False,
            conv_peak_encoder=False,
            peak_encoder_type="multiscale",
            max_mz=max_mz,
            min_mz=min_mz,
            max_charge=max_charge,
            use_meta_token=False,
            cfg=fm_cfg,
        )
        if ar_warmstart_ckpt is not None:
            sd = torch.load(ar_warmstart_ckpt, map_location="cpu", weights_only=False)
            state = sd["state_dict"] if "state_dict" in sd else sd["model"]
            self.base.load_state_dict(state, strict=True)
        elif foundation_checkpoint is not None:
            self.base.load_encoder_from_foundation(foundation_checkpoint)

        # Spectrum semantic pooling + zero-init memory token
        self.spec_pool = AttentionPool(dim_model, dim_model)
        self.spec_to_mem = nn.Linear(dim_model, dim_model)
        nn.init.zeros_(self.spec_to_mem.weight)
        nn.init.zeros_(self.spec_to_mem.bias)

        # Prefix + Residual Mass-Aware AR conditioning (zero-init)
        masses = torch.zeros(self.vocab_size, dtype=torch.float32)
        for idx, res in residue_set.index_to_residue.items():
            if idx > 2 and res in residue_set.residue_masses:
                masses[idx] = float(residue_set.residue_masses[res])
        self.register_buffer("res_masses", masses, persistent=False)
        self.mass_enc = FourierMassEncoder(128)
        self.mass_proj = nn.Linear(256, dim_model)
        nn.init.zeros_(self.mass_proj.weight)
        nn.init.zeros_(self.mass_proj.bias)

        # ESM-2 35M PTM encoder + HardInfoNCE
        self.esm_encoder = ESM2PTMPeptideEncoder(
            residue_set=residue_set,
            ckpt_dir=esm_ckpt_dir,
            dim_out=dim_model,
            unfreeze_last_n=unfreeze_esm_layers,
        )
        self.infonce = StableHardInfoNCE(tau=0.07)

        # Gated ESM cross-attention blocks interleaved after last n_esm_gated_layers decoder layers
        self.esm_blocks = nn.ModuleList(
            [ZeroGatedESMXAttnBlock(dim_model=dim_model, n_head=n_head, dropout=dropout) for _ in range(n_esm_gated_layers)]
        )

    @property
    def residue_set(self) -> ResidueSet:
        return self._residue_set

    def get_residue_masses(self, mass_scale: int) -> torch.Tensor:
        return self.base.get_residue_masses(mass_scale)

    def get_eos_index(self) -> int:
        return self.base.get_eos_index()

    def get_empty_index(self) -> int:
        return self.base.get_empty_index()

    def decode(self, sequence: torch.Tensor) -> list[str]:
        return self.base.decode(sequence)

    def encode_with_sem(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, x_mask = self.base._encoder(spectra, precursors, spectra_mask)
        z_spec = self.spec_pool(x, x_mask)
        sem_tok = self.spec_to_mem(z_spec).unsqueeze(1)
        x_aug = torch.cat([sem_tok, x], dim=1)
        sem_mask = torch.zeros((x_mask.shape[0], 1), dtype=torch.bool, device=x_mask.device)
        x_mask_aug = torch.cat([sem_mask, x_mask], dim=1)
        return x_aug, x_mask_aug, z_spec

    def _prepare_dec_inputs(
        self,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        y: Optional[torch.Tensor],
        y_mask: Optional[torch.Tensor],
        p: torch.Tensor,
        add_bos: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        masses = self.base.peak_encoder.encode_mass(p[:, None, [0]])
        chg_idx = (p[:, 1].long() - 1).clamp(min=0, max=self.base.charge_encoder.num_embeddings - 1)
        charges = self.base.charge_encoder(chg_idx)
        prec_tok = masses + charges[:, None, :]
        x_full = torch.cat([prec_tok, spec_mem], dim=1)
        prec_mask = torch.zeros((spec_mask.shape[0], 1), dtype=torch.bool, device=spec_mask.device)
        x_mask_full = torch.cat([prec_mask, spec_mask], dim=1)

        if y is None:
            y = torch.full((x_full.shape[0], 1), self._residue_set.SOS_INDEX, dtype=torch.long, device=x_full.device)
        elif add_bos:
            bos = torch.full((y.shape[0], 1), self._residue_set.SOS_INDEX, dtype=y.dtype, device=y.device)
            y = torch.cat([bos, y], dim=1)
            if y_mask is not None:
                bos_mask = torch.zeros((y_mask.shape[0], 1), dtype=torch.bool, device=y_mask.device)
                y_mask = torch.cat([bos_mask, y_mask], dim=1)

        y_emb = self.base.aa_embed(y)
        if y_mask is None:
            y_mask = y == self._residue_set.PAD_INDEX

        step_m = self.res_masses[y]
        prefix_m = torch.cumsum(step_m, dim=1)
        target_m = (p[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
        residual_m = (target_m - prefix_m).clamp(min=0.0)
        mass_feats = torch.cat(
            [self.mass_enc(prefix_m.unsqueeze(-1)), self.mass_enc(residual_m.unsqueeze(-1))], dim=-1
        )
        y_emb = y_emb + self.mass_proj(mass_feats)
        y_emb = self.base.aa_pos_embed(y_emb)
        c_mask = self.base._get_causal_mask(y_emb.shape[1]).to(y_emb.device)
        return y_emb, y_mask, c_mask, x_full, x_mask_full

    def _decode_with_esm(
        self,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        esm_mem: Optional[torch.Tensor],
        esm_mask: Optional[torch.Tensor],
        y: Optional[torch.Tensor],
        y_mask: Optional[torch.Tensor],
        p: torch.Tensor,
        add_bos: bool = True,
    ) -> torch.Tensor:
        y_emb, y_mask, c_mask, x_full, x_mask_full = self._prepare_dec_inputs(
            spec_mem, spec_mask, y, y_mask, p, add_bos=add_bos
        )
        h = y_emb
        start_esm = self.decoder_layers - self.n_esm_gated_layers
        for li, layer in enumerate(self.base.decoder.layers):
            h = layer(
                h,
                x_full,
                tgt_mask=c_mask,
                tgt_key_padding_mask=y_mask,
                memory_key_padding_mask=x_mask_full,
            )
            if esm_mem is not None and li >= start_esm:
                h = self.esm_blocks[li - start_esm](h, esm_mem, esm_mask)
        if self.base.decoder.norm is not None:
            h = self.base.decoder.norm(h)
        return self.base.head(h)

    @staticmethod
    def _reverse_valid_tokens(tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, L = tokens.shape
        out = torch.zeros_like(tokens)
        for b in range(B):
            n = int(lengths[b].item())
            if n > 0:
                out[b, :n] = torch.flip(tokens[b, :n], dims=[0])
        return out

    @torch.no_grad()
    def _fast_base_greedy(
        self,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        precursors: torch.Tensor,
        max_len: int = MAX_DRAFT_LEN,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pass-1 fast greedy decoding without ESM gating to produce non-leaky draft sequences."""
        B = spec_mem.shape[0]
        device = spec_mem.device
        eos_id = int(self._residue_set.EOS_INDEX)
        seqs = torch.zeros((B, 0), dtype=torch.long, device=device)
        finished = torch.zeros((B,), dtype=torch.bool, device=device)
        lengths = torch.zeros((B,), dtype=torch.long, device=device)

        for step in range(max_len):
            logits = self._decode_with_esm(
                spec_mem, spec_mask, None, None, seqs if step > 0 else None, None, precursors, add_bos=(step > 0)
            )
            nxt = logits[:, -1, :].argmax(dim=-1)
            newly_done = (~finished) & (nxt == eos_id)
            lengths = torch.where(newly_done, torch.full_like(lengths, step), lengths)
            finished = finished | newly_done
            nxt_clean = torch.where(finished, torch.zeros_like(nxt), nxt)
            seqs = torch.cat([seqs, nxt_clean.unsqueeze(1)], dim=1)
            if finished.all():
                break

        lengths = torch.where(finished, lengths, torch.full_like(lengths, seqs.shape[1]))
        return seqs, lengths

    def forward_train(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: torch.Tensor,
        peptides_rev: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        x_aug, x_mask_aug, z_spec = self.encode_with_sem(spectra, precursors, spectra_mask)
        peptides_fwd = self._reverse_valid_tokens(peptides_rev, target_lengths)

        # Non-leaky noisy draft for ESM-2 35M token context
        draft_ids, draft_pad_mask = self.esm_encoder.make_noisy_drafts(peptides_fwd, target_lengths)
        h_esm = self.esm_encoder.encode_esm_ids(draft_ids, draft_pad_mask)

        y_mask = peptides_rev == self._residue_set.PAD_INDEX
        ar_logits = self._decode_with_esm(
            x_aug, x_mask_aug, h_esm, draft_pad_mask, peptides_rev, y_mask, precursors, add_bos=True
        )

        # Global alignment on clean positive + hard negatives
        z_pep_pos = self.esm_encoder(peptides_fwd, target_lengths)
        hard_negs = self.esm_encoder.generate_hard_negatives(peptides_fwd, target_lengths, num_neg=2)
        B, K, L = hard_negs.shape
        z_pep_syn = self.esm_encoder(
            hard_negs.view(B * K, L),
            target_lengths.unsqueeze(1).expand(B, K).reshape(B * K),
        ).view(B, K, -1)
        il_hashes = self.esm_encoder.compute_il_hashes(peptides_fwd, target_lengths)
        loss_nce, stats = self.infonce(z_spec, z_pep_pos, z_pep_syn, il_hashes)
        return ar_logits, loss_nce, stats

    # Decodable interface for KnapsackBeamSearchDecoder (stateless fixed-width ESM memory tail)
    def init(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        x_aug, x_mask_aug, _ = self.encode_with_sem(spectra, precursors, spectra_mask)
        draft_rev, draft_lens = self._fast_base_greedy(x_aug, x_mask_aug, precursors, max_len=MAX_DRAFT_LEN)
        draft_fwd = self._reverse_valid_tokens(draft_rev, draft_lens)

        B = x_aug.shape[0]
        device = x_aug.device
        if draft_fwd.shape[1] < MAX_DRAFT_LEN:
            pad_w = MAX_DRAFT_LEN - draft_fwd.shape[1]
            draft_fwd = torch.cat([draft_fwd, torch.zeros((B, pad_w), dtype=torch.long, device=device)], dim=1)
        else:
            draft_fwd = draft_fwd[:, :MAX_DRAFT_LEN]
        draft_lens = draft_lens.clamp(min=1, max=MAX_DRAFT_LEN)

        h_esm, esm_mask, _ = self.esm_encoder.encode_with_tokens(draft_fwd, draft_lens)
        mem_cat = torch.cat([x_aug, h_esm], dim=1)
        mask_cat = torch.cat([x_mask_aug, esm_mask], dim=1)

        logits = self._decode_with_esm(x_aug, x_mask_aug, h_esm, esm_mask, None, None, precursors, add_bos=False)
        return (mem_cat, mask_cat), torch.log_softmax(logits[:, -1, :], dim=-1)

    def score_candidates(
        self,
        sequences: torch.Tensor,
        precursor_mass_charge: torch.Tensor,
        spectra: torch.Tensor,
        spectra_mask: torch.Tensor,
    ) -> torch.Tensor:
        spec_mem = spectra[:, :-MAX_DRAFT_LEN, :]
        spec_mask = spectra_mask[:, :-MAX_DRAFT_LEN]
        esm_mem = spectra[:, -MAX_DRAFT_LEN:, :]
        esm_mask = spectra_mask[:, -MAX_DRAFT_LEN:]
        y = sequences if sequences.shape[1] > 0 else None
        logits = self._decode_with_esm(
            spec_mem, spec_mask, esm_mem, esm_mask, y, None, precursor_mass_charge, add_bos=(y is not None)
        )
        return torch.log_softmax(logits[:, -1, :], dim=-1)
