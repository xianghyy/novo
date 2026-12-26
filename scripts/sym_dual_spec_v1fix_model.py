"""SymDualSpec: Gate-Free, LoRA-Free, Single-Stage Bidirectional De Novo Model.

Supports exact controlled comparison:
  - decoder_mode="shared" (SymDualSpec-1Dec, ~214M total):
      1 symmetric shared 9L Pre-LN Causal Decoder (d=768, ff=3072) + direction_embed
      + 1 shared 2L NAR cross-attention block stack.
  - decoder_mode="dual" (SymDualSpec-2Dec, ~306M total):
      2 independent 9L Pre-LN Causal Decoders (c_layers, n_layers)
      + 2 independent 2L NAR cross-attention block stacks.

Single pretrained weight source:
  - weight/fm/instanovo-fm-v0.1.0.ckpt (12L InstaNovo-FM Encoder, 87.39M params).
  - Encoder is frozen during warmup (first 5% of steps), then optionally unfrozen at 0.1x LR
    (pass freeze_encoder=True to keep it permanently frozen).

Zero learnable gates, zero LoRA adapters, zero multi-stage warmstart patches.
Bug 1 fixed: N-stream 1+ complement strictly subtracts PROTON_MASS.
Bug 2 fixed: ContinuousSpectralKernelHead excludes N-term mod pseudo b1 peaks.
Bug 3 fixed: score_pure_directions applies phys_kernel before log_softmax.
"""

from __future__ import annotations

import copy
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fm_in12_dual_stream_v3_model import (
    PROTON_MASS,
    ContinuousSpectralKernelHead,
    PhysSpectrumRefiner,
    sample_uniform_triangle_schedule,
)
from fm_in12_dual_stream_v5_model import CompactSharedLatentCoordinator, LightNARXAttnBlock
from fm_in12_esm35m_model import FourierMassEncoder
from fm_primenovo_model import PrecursorMassEncoder, SinusoidalPositionalEncoder
from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.model import DownstreamDeNovo

MAX_NAR_LEN = 40


class PreLNCompactCTCNARCanvas(nn.Module):
    """Pre-LN 4L d=512 bidirectional NAR canvas with direct CTC linear head."""

    def __init__(
        self,
        vocab_size: int,
        dim_spec: int = 768,
        dim_nar: int = 512,
        n_head: int = 8,
        dim_ff: int = 1536,
        n_layers: int = 4,
        max_nar_len: int = MAX_NAR_LEN,
        max_charge: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_nar_len = max_nar_len
        self.in_proj = nn.Sequential(
            nn.LayerNorm(dim_spec),
            nn.Linear(dim_spec, dim_nar),
            nn.GELU(),
            nn.Linear(dim_nar, dim_nar),
        )
        self.mass_encoder = PrecursorMassEncoder(dim_nar)
        self.charge_encoder = nn.Embedding(max_charge, dim_nar)
        nn.init.normal_(self.charge_encoder.weight, std=0.02)
        self.pos_encoder = SinusoidalPositionalEncoder(dim_nar, max_len=max_nar_len + 4)
        layer = nn.TransformerDecoderLayer(
            d_model=dim_nar,
            nhead=n_head,
            dim_feedforward=dim_ff,
            batch_first=True,
            dropout=dropout,
            norm_first=True,
            activation="gelu",
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(dim_nar)
        self.ctc_head = nn.Linear(dim_nar, vocab_size)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(dim_nar),
            nn.Linear(dim_nar, dim_spec),
            nn.GELU(),
            nn.Linear(dim_spec, dim_spec),
        )

    def forward(
        self, x_phys: torch.Tensor, x_mask: torch.Tensor, precursors: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mem = self.in_proj(x_phys)
        masses = self.mass_encoder(precursors[:, None, [0]].float())
        chg_idx = (precursors[:, 1].long() - 1).clamp(min=0, max=self.charge_encoder.num_embeddings - 1)
        charges = self.charge_encoder(chg_idx)
        prec_emb = masses + charges[:, None, :]
        h = self.pos_encoder(prec_emb.repeat(1, self.max_nar_len, 1))
        for mod in self.layers:
            h = mod(h, mem, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=x_mask)
        h = self.final_norm(h)
        ctc_logits = self.ctc_head(h)
        h_nar = self.out_proj(h)
        return h_nar, ctc_logits


def _make_preln_decoder_layers(
    n_layers: int, dim_model: int, n_head: int, dim_feedforward: int, dropout: float
) -> nn.ModuleList:
    proto = nn.TransformerDecoderLayer(
        d_model=dim_model,
        nhead=n_head,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        batch_first=True,
        norm_first=True,
        activation="gelu",
    )
    return nn.ModuleList([copy.deepcopy(proto) for _ in range(n_layers)])


class SymDualSpec(nn.Module):
    """Clean single-stage bidirectional de novo model (shared 1-Dec vs independent 2-Dec)."""

    def __init__(
        self,
        residue_set: ResidueSet,
        fm_ckpt: Optional[str] = None,
        decoder_mode: str = "shared",
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        encoder_layers: int = 12,
        decoder_layers: int = 9,
        n_nar_layers: int = 2,
        dropout: float = 0.1,
        max_mz: float = 2500.0,
        min_mz: float = 50.0,
        max_charge: int = 10,
        max_nar_len: int = MAX_NAR_LEN,
        use_bf16: bool = True,
        ctc_lambda: float = 0.1,
        use_nar: bool = True,
        use_phys_refiner: bool = True,
        use_coord: bool = True,
        use_phys_kernel: bool = True,
    ) -> None:
        super().__init__()
        if decoder_mode not in ("shared", "dual"):
            raise ValueError(f"Unsupported decoder_mode={decoder_mode}; expected 'shared' or 'dual'")

        self._residue_set = residue_set
        self.decoder_mode = decoder_mode
        self.use_nar = bool(use_nar)
        self.use_phys_refiner = bool(use_phys_refiner)
        self.use_coord = bool(use_coord)
        self.use_phys_kernel = bool(use_phys_kernel)
        self.dim_model = dim_model
        self.decoder_layers = decoder_layers
        self.n_nar_layers = n_nar_layers
        self.max_mz = max_mz
        self.min_mz = min_mz
        self.max_nar_len = max_nar_len
        self.vocab_size = len(residue_set)
        self.sos_idx = int(residue_set.SOS_INDEX)
        self.eos_idx = int(residue_set.EOS_INDEX)
        self.pad_idx = int(residue_set.PAD_INDEX)
        self.use_bf16 = use_bf16
        self.encoder_trainable = False

        res_masses = torch.zeros((self.vocab_size,), dtype=torch.float32)
        for idx, tok in enumerate(residue_set.vocab):
            if tok not in residue_set.special_tokens:
                res_masses[idx] = float(residue_set.residue_masses.get(tok, 0.0))
        self.register_buffer("res_masses", res_masses, persistent=False)

        # Bug 2 fix: exclude non-alpha N-terminal modification tokens ([UNIMOD:1/5/385]) from pseudo b1 peak scoring
        valid_aa = torch.zeros((self.vocab_size,), dtype=torch.float32)
        for idx, tok in enumerate(residue_set.vocab):
            if tok not in residue_set.special_tokens and tok[0].isalpha() and res_masses[idx] > 0:
                valid_aa[idx] = 1.0
        self.register_buffer("valid_aa_mask", valid_aa, persistent=False)

        # 1. Single pretrained 12L InstaNovo-FM Encoder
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
        src_fm = DownstreamDeNovo(
            residue_set=residue_set,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            encoder_layers=encoder_layers,
            decoder_layers=1,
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
        if fm_ckpt is not None:
            ck = torch.load(fm_ckpt, map_location="cpu", weights_only=False)
            raw_sd = ck.get("state_dict", ck.get("model", ck))
            enc_sd = {
                k: v
                for k, v in raw_sd.items()
                if k.startswith(("encoder.", "peak_encoder.", "pad_token", "latent_token"))
            }
            inc = src_fm.load_state_dict(enc_sd, strict=False)
            assert not inc.unexpected_keys, f"Unexpected encoder keys: {inc.unexpected_keys}"
            missing_enc = [
                k for k in inc.missing_keys if not k.startswith(("decoder.", "aa_", "charge_", "head."))
            ]
            assert not missing_enc, f"Missing encoder keys: {missing_enc}"
            print(f"[INIT] Loaded {len(enc_sd)} pretrained FM encoder keys from {fm_ckpt}", flush=True)

        self.spec_encoder = src_fm
        for attr in ("decoder", "head", "aa_embed", "charge_encoder", "aa_pos_embed"):
            if hasattr(self.spec_encoder, attr):
                delattr(self.spec_encoder, attr)

        # 2. Physical Spectrum Refiner (2L, intensity + 2+ neutral + pairwise dmz biases)
        if self.use_phys_refiner:
            self.phys_refiner = PhysSpectrumRefiner(dim_model=dim_model, n_head=n_head, n_layers=2, dropout=dropout)
        else:
            self.phys_refiner = None

        # 3. Pre-LN Direct CTC-Supervised Compact 4L NAR Canvas (d=512, ff=1536)
        if self.use_nar:
            self.nar_canvas = PreLNCompactCTCNARCanvas(
                vocab_size=self.vocab_size,
                dim_spec=dim_model,
                dim_nar=512,
                n_head=8,
                dim_ff=1536,
                n_layers=4,
                max_nar_len=max_nar_len,
                max_charge=max_charge,
                dropout=dropout,
            )
        else:
            self.nar_canvas = None

        # 4. N-stream aligned physical complement embeddings
        self.comp_mass_enc = FourierMassEncoder(dim_model=128)
        self.comp_mass_proj = nn.Linear(128, dim_model)
        self.comp_2p_proj = nn.Linear(128, dim_model)
        nn.init.normal_(self.comp_mass_proj.weight, std=1e-3)
        nn.init.zeros_(self.comp_mass_proj.bias)
        nn.init.normal_(self.comp_2p_proj.weight, std=1e-3)
        nn.init.zeros_(self.comp_2p_proj.bias)

        # 5. Lightweight independent C/N I/O (respects tryptic HCD y/b & N-term mod asymmetry)
        self.aa_pos_embed = SinusoidalPositionalEncoder(dim_model, max_len=64)
        self.direction_embed = nn.Embedding(2, dim_model)  # 0=C->N, 1=N->C

        self.c_aa_embed = nn.Embedding(self.vocab_size, dim_model, padding_idx=self.pad_idx)
        self.c_charge_encoder = nn.Embedding(max_charge, dim_model)
        self.c_mass_enc = FourierMassEncoder(dim_model=128)
        self.c_mass_proj = nn.Linear(256, dim_model)
        self.c_head = nn.Linear(dim_model, self.vocab_size)

        self.n_aa_embed = nn.Embedding(self.vocab_size, dim_model, padding_idx=self.pad_idx)
        self.n_charge_encoder = nn.Embedding(max_charge, dim_model)
        self.n_mass_enc = FourierMassEncoder(dim_model=128)
        self.n_mass_proj = nn.Linear(256, dim_model)
        self.n_head = nn.Linear(dim_model, self.vocab_size)

        # Proper Transformer embedding/residual init (avoid N(0,1) norm=27.7 shock into Pre-LN)
        for emb in (
            self.direction_embed,
            self.c_aa_embed,
            self.n_aa_embed,
            self.c_charge_encoder,
            self.n_charge_encoder,
        ):
            nn.init.normal_(emb.weight, std=0.02)
        with torch.no_grad():
            self.c_aa_embed.weight[self.pad_idx].zero_()
            self.n_aa_embed.weight[self.pad_idx].zero_()
        for proj in (self.c_mass_proj, self.n_mass_proj):
            nn.init.normal_(proj.weight, std=1e-3)
            nn.init.zeros_(proj.bias)
        nn.init.normal_(self.c_head.weight, std=0.02)
        nn.init.zeros_(self.c_head.bias)
        nn.init.normal_(self.n_head.weight, std=0.02)
        nn.init.zeros_(self.n_head.bias)

        # 6. Core Pre-LN 9L Causal Decoder(s): shared 1-Dec vs independent 2-Dec
        if self.decoder_mode == "shared":
            self.shared_layers = _make_preln_decoder_layers(decoder_layers, dim_model, n_head, dim_feedforward, dropout)
            self.shared_final_norm = nn.LayerNorm(dim_model)
            self.shared_nar_blocks = (
                nn.ModuleList(
                    [LightNARXAttnBlock(dim_model=dim_model, n_head=n_head, dim_ff=768, dropout=dropout) for _ in range(n_nar_layers)]
                )
                if self.use_nar
                else None
            )
        else:
            self.c_layers = _make_preln_decoder_layers(decoder_layers, dim_model, n_head, dim_feedforward, dropout)
            self.c_final_norm = nn.LayerNorm(dim_model)
            self.c_nar_blocks = (
                nn.ModuleList(
                    [LightNARXAttnBlock(dim_model=dim_model, n_head=n_head, dim_ff=768, dropout=dropout) for _ in range(n_nar_layers)]
                )
                if self.use_nar
                else None
            )
            self.n_layers = _make_preln_decoder_layers(decoder_layers, dim_model, n_head, dim_feedforward, dropout)
            self.n_final_norm = nn.LayerNorm(dim_model)
            self.n_nar_blocks = (
                nn.ModuleList(
                    [LightNARXAttnBlock(dim_model=dim_model, n_head=n_head, dim_ff=768, dropout=dropout) for _ in range(n_nar_layers)]
                )
                if self.use_nar
                else None
            )

        # 7. Compact 384-d SharedLatentCoordinator + Fixed ContinuousSpectralKernelHead
        if self.use_coord:
            self.meeting = CompactSharedLatentCoordinator(
                vocab_size=self.vocab_size, dim_model=dim_model, dim_coord=384, n_head=8, dim_ff=1024, n_layers=2, dropout=dropout
            )
            if not self.use_nar:
                for p in self.meeting.proj_nar.parameters():
                    p.requires_grad = False
        else:
            self.meeting = None
        if self.use_phys_kernel:
            self.phys_kernel = ContinuousSpectralKernelHead(
                res_masses=self.res_masses, vocab_size=self.vocab_size, valid_aa_mask=self.valid_aa_mask
            )
        else:
            self.phys_kernel = None

        # Canonical ESPnet / PrimeNovo hybrid CTC-Attention convex weight (Bug 2 fix: zero drift)
        if not (0.0 <= ctc_lambda < 1.0):
            raise ValueError(f"ctc_lambda must be in [0, 1), got {ctc_lambda}")
        self.ctc_lambda = float(ctc_lambda)

        # Default start with encoder frozen (matches warmup freeze schedule)
        self.set_encoder_trainable(False)

    @property
    def residue_set(self) -> ResidueSet:
        return self._residue_set

    def get_residue_masses(self, mass_scale: int) -> torch.Tensor:
        return torch.round(self.res_masses * mass_scale).long()

    def get_eos_index(self) -> int:
        return self.eos_idx

    def get_empty_index(self) -> int:
        return self.pad_idx

    def set_encoder_trainable(self, flag: bool) -> None:
        self.encoder_trainable = bool(flag)
        for p in self.spec_encoder.parameters():
            p.requires_grad = self.encoder_trainable
        if self.encoder_trainable:
            # Keep pad_token frozen (prevents DDP unused-param crash on 400/400-peak batches)
            # and keep peak_encoder.freqs frozen (0.00% drift in v1, prevents numerical instability)
            if hasattr(self.spec_encoder, "pad_token") and isinstance(self.spec_encoder.pad_token, nn.Parameter):
                self.spec_encoder.pad_token.requires_grad = False
            if hasattr(self.spec_encoder, "peak_encoder") and hasattr(self.spec_encoder.peak_encoder, "freqs"):
                if isinstance(self.spec_encoder.peak_encoder.freqs, nn.Parameter):
                    self.spec_encoder.peak_encoder.freqs.requires_grad = False
            self.spec_encoder.train()
        else:
            self.spec_encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.encoder_trainable:
            self.spec_encoder.eval()
        return self

    def reverse_sequences(self, peptides: torch.Tensor, target_lengths: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(peptides)
        for b in range(peptides.shape[0]):
            L = int(target_lengths[b].item())
            if L > 0:
                out[b, :L] = torch.flip(peptides[b, :L], dims=[0])
        return out

    def _extract_peak_physics(
        self, spectra: torch.Tensor, spectra_mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mz_norm = spectra[:, :, 0].float()
        mz_da = (mz_norm * self.max_mz).clamp(min=0.0)
        inten = spectra[:, :, 1].float().clamp(min=0.0)
        pad_mask = (mz_norm == 0) if spectra_mask is None else (spectra_mask.bool() | (mz_norm == 0))
        inten = inten.masked_fill(pad_mask, 0.0)
        max_i = inten.amax(dim=1, keepdim=True).clamp(min=1e-12)
        rel = (inten / max_i).clamp(min=0.0)
        r_k = torch.sqrt(rel).masked_fill(pad_mask, 0.0)
        log_r = torch.log(1e-3 + r_k).masked_fill(pad_mask, 0.0)
        return mz_da, r_k, log_r, pad_mask

    def attach_n_complement(self, x_mem: torch.Tensor, comp_1p_da: torch.Tensor, comp_2p_da: torch.Tensor) -> torch.Tensor:
        n_peaks = comp_1p_da.shape[1]
        n_prefix = x_mem.shape[1] - n_peaks
        c1 = self.comp_mass_proj(self.comp_mass_enc(comp_1p_da).to(self.comp_mass_proj.weight.dtype))
        c2 = self.comp_2p_proj(self.comp_mass_enc(comp_2p_da).to(self.comp_2p_proj.weight.dtype))
        comp_feats = c1 + c2
        if n_prefix > 0:
            pad_pref = torch.zeros((x_mem.shape[0], n_prefix, x_mem.shape[2]), dtype=comp_feats.dtype, device=x_mem.device)
            comp_feats = torch.cat([pad_pref, comp_feats], dim=1)
        return x_mem + comp_feats.to(x_mem.dtype)

    def encode_memories(
        self, spectra: torch.Tensor, precursors: torch.Tensor, spectra_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        mz_da, r_k, log_r, pad_mask = self._extract_peak_physics(spectra, spectra_mask)
        # Run pretrained FM encoder (incl. trainable Fourier peak_encoder) in FP32 to prevent bf16 backward explosion
        if self.encoder_trainable and self.training and torch.is_grad_enabled():
            with torch.amp.autocast("cuda", enabled=False):
                x_lcfm, x_mask = self.spec_encoder._encoder(spectra.float(), precursors.float(), spectra_mask)
        else:
            self.spec_encoder.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                x_lcfm, x_mask = self.spec_encoder._encoder(spectra.float(), precursors.float(), spectra_mask)

        if self.use_phys_refiner:
            x_phys = self.phys_refiner(x_lcfm, x_mask, mz_da, r_k, log_r)
            n_pref = x_phys.shape[1] - mz_da.shape[1]
            log_r_aug = F.pad(log_r, (n_pref, 0), value=0.0)
        else:
            x_phys = x_lcfm
            log_r_aug = torch.zeros((x_phys.shape[0], x_phys.shape[1]), dtype=torch.float32, device=x_phys.device)

        if self.use_nar:
            h_nar, nar_ctc_logits = self.nar_canvas(x_phys, x_mask, precursors)
            nar_mask = torch.zeros((h_nar.shape[0], h_nar.shape[1]), dtype=torch.bool, device=h_nar.device)
        else:
            h_nar = None
            nar_ctc_logits = None
            nar_mask = None

        # Bug 1 fix: strictly subtract PROTON_MASS for neutral prefix complement coordinate
        n1_da = (mz_da - PROTON_MASS).clamp(min=0.0)
        comp_1p_da = (precursors[:, 0:1].float() - n1_da).clamp(min=0.0).unsqueeze(-1)
        n2_da = 2.0 * n1_da
        comp_2p_da = (precursors[:, 0:1].float() - n2_da).clamp(min=0.0).unsqueeze(-1)
        x_n_mem = self.attach_n_complement(x_phys, comp_1p_da, comp_2p_da)

        return {
            "x_c_mem": x_phys,
            "x_phys": x_phys,
            "x_n_mem": x_n_mem,
            "x_mask": x_mask,
            "h_nar": h_nar,
            "nar_ctc_logits": nar_ctc_logits,
            "nar_mask": nar_mask,
            "mz_da": mz_da,
            "r_k": r_k,
            "pad_mask": pad_mask,
            "log_r_aug": log_r_aug,
        }

    def forward_stream_states(
        self,
        direction: str,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        nar_mem: torch.Tensor,
        nar_mask: torch.Tensor,
        y: Optional[torch.Tensor],
        p: torch.Tensor,
        add_bos: bool = True,
    ) -> torch.Tensor:
        if direction == "c":
            aa_emb_mod, chg_enc, mass_enc, mass_proj = self.c_aa_embed, self.c_charge_encoder, self.c_mass_enc, self.c_mass_proj
            dir_id = 0
            if self.decoder_mode == "shared":
                layers, final_norm, nar_blocks = self.shared_layers, self.shared_final_norm, self.shared_nar_blocks
            else:
                layers, final_norm, nar_blocks = self.c_layers, self.c_final_norm, self.c_nar_blocks
        elif direction == "n":
            aa_emb_mod, chg_enc, mass_enc, mass_proj = self.n_aa_embed, self.n_charge_encoder, self.n_mass_enc, self.n_mass_proj
            dir_id = 1
            if self.decoder_mode == "shared":
                layers, final_norm, nar_blocks = self.shared_layers, self.shared_final_norm, self.shared_nar_blocks
            else:
                layers, final_norm, nar_blocks = self.n_layers, self.n_final_norm, self.n_nar_blocks
        else:
            raise ValueError(f"Unknown direction: {direction}")

        with torch.amp.autocast("cuda", enabled=False):
            masses = self.spec_encoder.peak_encoder.encode_mass(p[:, None, [0]].float())
        masses = masses.to(chg_enc.weight.dtype)
        chg_idx = (p[:, 1].long() - 1).clamp(min=0, max=chg_enc.num_embeddings - 1)
        charges = chg_enc(chg_idx)
        prec_tok = masses + charges[:, None, :]
        x_full = torch.cat([prec_tok, spec_mem], dim=1)
        prec_mask = torch.zeros((spec_mask.shape[0], 1), dtype=torch.bool, device=spec_mask.device)
        x_mask_full = torch.cat([prec_mask, spec_mask], dim=1)

        if y is None:
            y = torch.full((x_full.shape[0], 1), self.sos_idx, dtype=torch.long, device=x_full.device)
        elif add_bos:
            bos = torch.full((y.shape[0], 1), self.sos_idx, dtype=y.dtype, device=y.device)
            y = torch.cat([bos, y], dim=1)

        y_mask = y == self.pad_idx
        y_emb = aa_emb_mod(y) + self.direction_embed.weight[dir_id].view(1, 1, -1).to(aa_emb_mod.weight.dtype)

        step_m = self.res_masses[y]
        prefix_m = torch.cumsum(step_m, dim=1)
        target_m = (p[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
        residual_m = (target_m - prefix_m).clamp(min=0.0)
        mass_feats = torch.cat([mass_enc(prefix_m.unsqueeze(-1)), mass_enc(residual_m.unsqueeze(-1))], dim=-1).to(
            mass_proj.weight.dtype
        )
        y_emb = y_emb + mass_proj(mass_feats).to(y_emb.dtype)
        y_emb = self.aa_pos_embed(y_emb)

        T = y.shape[1]
        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=y.device), diagonal=1)

        h = y_emb
        start_nar = self.decoder_layers - self.n_nar_layers
        for li, layer in enumerate(layers):
            h = layer(
                h,
                x_full,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=y_mask,
                memory_key_padding_mask=x_mask_full,
                tgt_is_causal=True,
            )
            if self.use_nar and nar_mem is not None and nar_blocks is not None and li >= start_nar:
                h = nar_blocks[li - start_nar](h, nar_mem, nar_mask)
        return final_norm(h)

    def _run_meeting(
        self,
        h_c: torch.Tensor,
        h_n: torch.Tensor,
        delta_m: torch.Tensor,
        mass_c: torch.Tensor,
        mass_n: torch.Tensor,
        precursors: torch.Tensor,
        mem: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_coord and self.meeting is not None:
            h_nar_in = mem["h_nar"]
            if h_nar_in is None:
                h_nar_in = torch.zeros((h_c.shape[0], 1, h_c.shape[2]), dtype=h_c.dtype, device=h_c.device)
            logits_c, logits_n = self.meeting(
                h_c, h_n, delta_m, h_nar_in, mem["x_phys"], mem["x_mask"], mem["log_r_aug"]
            )
        else:
            logits_c, logits_n = self.c_head(h_c), self.n_head(h_n)
        if self.use_phys_kernel and self.phys_kernel is not None:
            logits_c, logits_n = self.phys_kernel(
                logits_c, logits_n, mass_c, mass_n, precursors[:, 0], mem["mz_da"], mem["r_k"], mem["pad_mask"]
            )
        return logits_c, logits_n

    def forward_train(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: torch.Tensor,
        peptides_rev: torch.Tensor,
        target_lengths: torch.Tensor,
        eval_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        mem = self.encode_memories(spectra, precursors, spectra_mask)
        peptides_fwd = self.reverse_sequences(peptides_rev, target_lengths)
        B = peptides_rev.shape[0]
        eos_col = torch.zeros((B, 1), dtype=peptides_rev.dtype, device=peptides_rev.device)

        h_c_all = self.forward_stream_states(
            "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], peptides_rev, precursors, add_bos=True
        )
        h_n_all = self.forward_stream_states(
            "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], peptides_fwd, precursors, add_bos=True
        )

        logits_c_pure = self.c_head(h_c_all)
        logits_n_pure = self.n_head(h_n_all)

        targets_c_pure = torch.cat([peptides_rev, eos_col], dim=1)
        targets_n_pure = torch.cat([peptides_fwd, eos_col], dim=1)
        for b in range(B):
            L = int(target_lengths[b].item())
            if L < targets_c_pure.shape[1]:
                targets_c_pure[b, L] = self.eos_idx
                targets_n_pure[b, L] = self.eos_idx

        max_states = 16 if eval_mode is None else None
        sched = sample_uniform_triangle_schedule(
            peptides_fwd=peptides_fwd,
            target_lengths=target_lengths,
            precursors=precursors,
            res_masses=self.res_masses,
            eos_idx=self.eos_idx,
            max_states=max_states,
            eval_mode=eval_mode,
        )
        T = sched["idx_c"].shape[1]
        b_idx = torch.arange(B, device=peptides_rev.device).unsqueeze(1).expand(B, T)
        h_c_sel = h_c_all[b_idx, sched["idx_c"]]
        h_n_sel = h_n_all[b_idx, sched["idx_n"]]

        logits_c_dual, logits_n_dual = self._run_meeting(
            h_c_sel, h_n_sel, sched["delta_m"], sched["mass_c"], sched["mass_n"], precursors, mem
        )

        return {
            "mem": mem,
            "peptides_fwd": peptides_fwd,
            "target_lengths": target_lengths,
            "nar_ctc_logits": mem["nar_ctc_logits"],
            "logits_c_pure": logits_c_pure,
            "targets_c_pure": targets_c_pure,
            "logits_n_pure": logits_n_pure,
            "targets_n_pure": targets_n_pure,
            "logits_c_dual": logits_c_dual,
            "logits_n_dual": logits_n_dual,
            "targets_c_dual": sched["target_c"],
            "targets_n_dual": sched["target_n"],
        }

    def compute_ctc_loss(
        self, nar_ctc_logits: Optional[torch.Tensor], peptides_fwd: torch.Tensor, target_lengths: torch.Tensor
    ) -> torch.Tensor:
        if (not self.use_nar) or (nar_ctc_logits is None):
            return torch.zeros((), dtype=torch.float32, device=peptides_fwd.device)
        # Strictly filter 1 <= L <= max_nar_len to prevent CTCLoss inf/NaN on long peptides
        valid = (target_lengths > 0) & (target_lengths <= self.max_nar_len)
        if not valid.any():
            return torch.zeros((), dtype=torch.float32, device=nar_ctc_logits.device)
        lp = F.log_softmax(nar_ctc_logits[valid].float(), dim=-1).transpose(0, 1)  # [T, Bv, V]
        B_v = lp.shape[1]
        in_lens = torch.full((B_v,), lp.shape[0], dtype=torch.long, device=lp.device)
        t_lens = target_lengths[valid].long()
        tgts = peptides_fwd[valid, : int(t_lens.max().item())].long()
        # Bug 1 fix: PyTorch CTCLoss(reduction="mean") already divides each sample loss by its target length
        return F.ctc_loss(lp, tgts, in_lens, t_lens, blank=0, reduction="mean", zero_infinity=True)

    def compute_swap_bt_loss(
        self,
        mem: Dict[str, torch.Tensor],
        precursors: torch.Tensor,
        peptides_fwd: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        B = peptides_fwd.shape[0]
        device = peptides_fwd.device
        idx_i = self._residue_set.residue_to_index.get("I", -1)
        idx_l = self._residue_set.residue_to_index.get("L", -1)
        il_set = {x for x in (idx_i, idx_l) if x >= 0}

        valid_b, chosen_k, seq_true_list, seq_swap_list = [], [], [], []
        mass_k_list, mass_u_list, mass_v_list, u_list, v_list, tm_list = [], [], [], [], [], []

        pep_cpu = peptides_fwd.detach().cpu().tolist()
        len_cpu = target_lengths.detach().cpu().tolist()
        mass_table = self.res_masses.detach().cpu().tolist()
        tm_cpu = (precursors[:, 0].float() - H2O_MASS).clamp(min=0.0).detach().cpu().tolist()

        for b in range(B):
            L = int(len_cpu[b])
            if L < 4:
                continue
            seq = pep_cpu[b][:L]
            cand_ks = [
                k
                for k in range(L - 1)
                if seq[k] != seq[k + 1]
                and not ({seq[k], seq[k + 1]} <= il_set)
                and self.valid_aa_mask[seq[k]].item() > 0.5
                and self.valid_aa_mask[seq[k + 1]].item() > 0.5
            ]
            if not cand_ks:
                continue
            k = cand_ks[int(torch.randint(0, len(cand_ks), (1,)).item())]
            u, v = seq[k], seq[k + 1]
            st = torch.tensor(seq[: k + 2], dtype=torch.long, device=device)
            sw = st.clone()
            sw[k], sw[k + 1] = v, u
            valid_b.append(b)
            chosen_k.append(k)
            seq_true_list.append(st)
            seq_swap_list.append(sw)
            mass_k_list.append(sum(float(mass_table[t]) for t in seq[:k]))
            mass_u_list.append(float(mass_table[u]))
            mass_v_list.append(float(mass_table[v]))
            u_list.append(u)
            v_list.append(v)
            tm_list.append(float(tm_cpu[b]))

        if not valid_b:
            return torch.zeros((), dtype=torch.float32, device=device)

        K = len(valid_b)
        b_t = torch.tensor(valid_b, dtype=torch.long, device=device)
        k_t = torch.tensor(chosen_k, dtype=torch.long, device=device)
        max_len = max(int(s.shape[0]) for s in seq_true_list)
        y_pair = torch.zeros((2 * K, max_len), dtype=torch.long, device=device)
        for idx in range(K):
            s_len = seq_true_list[idx].shape[0]
            y_pair[idx, :s_len] = seq_true_list[idx]
            y_pair[K + idx, :s_len] = seq_swap_list[idx]

        sub_b = torch.cat([b_t, b_t], dim=0)
        sub_prec = precursors[sub_b]
        sub_mem = {k_m: (v_m[sub_b] if v_m is not None else None) for k_m, v_m in mem.items()}

        h_n_all = self.forward_stream_states(
            "n", sub_mem["x_n_mem"], sub_mem["x_mask"], sub_mem["h_nar"], sub_mem["nar_mask"], y_pair, sub_prec, add_bos=True
        )
        h_c_zero = self.forward_stream_states(
            "c", sub_mem["x_c_mem"], sub_mem["x_mask"], sub_mem["h_nar"], sub_mem["nar_mask"], None, sub_prec, add_bos=False
        )[:, 0:1, :].expand(2 * K, 2, -1)

        p_idx = torch.arange(2 * K, device=device)
        k_pair = torch.cat([k_t, k_t], dim=0)
        h_n_steps = torch.stack([h_n_all[p_idx, k_pair], h_n_all[p_idx, k_pair + 1]], dim=1)

        mk_t = torch.tensor(mass_k_list, dtype=torch.float32, device=device)
        mu_t = torch.tensor(mass_u_list, dtype=torch.float32, device=device)
        mv_t = torch.tensor(mass_v_list, dtype=torch.float32, device=device)
        tm_t = torch.tensor(tm_list, dtype=torch.float32, device=device)

        mn_0 = torch.cat([mk_t, mk_t], dim=0)
        mn_1 = torch.cat([mk_t + mu_t, mk_t + mv_t], dim=0)
        mn_pair = torch.stack([mn_0, mn_1], dim=1)
        mc_pair = torch.zeros_like(mn_pair)
        dm_pair = (torch.cat([tm_t, tm_t], dim=0).unsqueeze(1).expand(2 * K, 2) - mn_pair).clamp(min=0.0)

        _, logits_n_pair = self._run_meeting(h_c_zero, h_n_steps, dm_pair, mc_pair, mn_pair, sub_prec, sub_mem)
        lp = F.log_softmax(logits_n_pair.float(), dim=-1)
        u_t = torch.tensor(u_list, dtype=torch.long, device=device)
        v_t = torch.tensor(v_list, dtype=torch.long, device=device)
        idx_k = torch.arange(K, device=device)
        s_true = lp[idx_k, 0, u_t] + lp[idx_k, 1, v_t]
        s_swap = lp[K + idx_k, 0, v_t] + lp[K + idx_k, 1, u_t]
        return F.softplus(s_swap - s_true).mean()

    def compute_loss(
        self,
        out: Dict[str, torch.Tensor],
        precursors: Optional[torch.Tensor] = None,
        target_lengths: Optional[torch.Tensor] = None,
        swap_weight: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        tl = target_lengths if target_lengths is not None else out["target_lengths"]
        peptides_fwd = out["peptides_fwd"]
        ctc_loss = self.compute_ctc_loss(out["nar_ctc_logits"], peptides_fwd, tl)

        lcp, tcp = out["logits_c_pure"].float(), out["targets_c_pure"]
        lnp, tnp = out["logits_n_pure"].float(), out["targets_n_pure"]
        lcd, tcd = out["logits_c_dual"].float(), out["targets_c_dual"]
        lnd, tnd = out["logits_n_dual"].float(), out["targets_n_dual"]

        vp = tcp != 0
        vd = tcd != 0
        ce_cp = F.cross_entropy(lcp[vp], tcp[vp])
        ce_np = F.cross_entropy(lnp[tnp != 0], tnp[tnp != 0])
        ce_cd = F.cross_entropy(lcd[vd], tcd[vd])
        ce_nd = F.cross_entropy(lnd[vd], tnd[vd])

        # Bug 2 fix: canonical hybrid CTC-Attention convex combination (ESPnet/PrimeNovo default lambda=0.1)
        ce_sum = ce_cp + ce_np + ce_cd + ce_nd
        if self.use_nar:
            total = (1.0 - self.ctc_lambda) * ce_sum + self.ctc_lambda * ctc_loss
        else:
            total = (1.0 - self.ctc_lambda) * ce_sum

        stats = {
            "cp": float(ce_cp.item()),
            "np": float(ce_np.item()),
            "cd": float(ce_cd.item()),
            "nd": float(ce_nd.item()),
            "ctc": float(ctc_loss.item()),
        }
        if swap_weight > 0.0 and precursors is not None:
            swap_bt = self.compute_swap_bt_loss(out["mem"], precursors, peptides_fwd, tl)
            total = total + float(swap_weight) * swap_bt
            stats["swap"] = float(swap_bt.item())
        return total, stats

    def forward(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: torch.Tensor,
        peptides_rev: torch.Tensor,
        target_lengths: torch.Tensor,
        eval_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.forward_train(spectra, precursors, spectra_mask, peptides_rev, target_lengths, eval_mode=eval_mode)

    @torch.no_grad()
    def init_dual(
        self, spectra: torch.Tensor, precursors: torch.Tensor, spectra_mask: Optional[torch.Tensor] = None
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and spectra.is_cuda) else nullcontext()
        with ctx:
            mem = self.encode_memories(spectra, precursors, spectra_mask)
            h_c0 = self.forward_stream_states("c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors, add_bos=False)[:, -1:, :]
            h_n0 = self.forward_stream_states("n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors, add_bos=False)[:, -1:, :]
            dm0 = (precursors[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
            z0 = torch.zeros_like(dm0)
            lc, ln = self._run_meeting(h_c0, h_n0, dm0, z0, z0, precursors, mem)
        return mem, torch.log_softmax(lc[:, 0, :].float(), dim=-1), torch.log_softmax(ln[:, 0, :].float(), dim=-1)

    @torch.no_grad()
    def score_dual_step(
        self,
        y_c: Optional[torch.Tensor],
        len_c: torch.Tensor,
        y_n: Optional[torch.Tensor],
        len_n: torch.Tensor,
        delta_m: torch.Tensor,
        precursors: torch.Tensor,
        mem: Dict[str, torch.Tensor],
        mass_c: Optional[torch.Tensor] = None,
        mass_n: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = mem["x_c_mem"].shape[0]
        b_idx = torch.arange(B, device=mem["x_c_mem"].device)
        if mass_c is None:
            mass_c = torch.zeros((B,), dtype=torch.float32, device=mem["x_c_mem"].device)
        if mass_n is None:
            mass_n = torch.zeros((B,), dtype=torch.float32, device=mem["x_c_mem"].device)
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and mem["x_c_mem"].is_cuda) else nullcontext()
        with ctx:
            h_c_all = self.forward_stream_states(
                "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_c, precursors, add_bos=(y_c is not None)
            )
            h_n_all = self.forward_stream_states(
                "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_n, precursors, add_bos=(y_n is not None)
            )
            h_c_cur = h_c_all[b_idx, len_c].unsqueeze(1)
            h_n_cur = h_n_all[b_idx, len_n].unsqueeze(1)
            lc, ln = self._run_meeting(
                h_c_cur, h_n_cur, delta_m.float().unsqueeze(1), mass_c.float().unsqueeze(1), mass_n.float().unsqueeze(1), precursors, mem
            )
        return torch.log_softmax(lc[:, 0, :].float(), dim=-1), torch.log_softmax(ln[:, 0, :].float(), dim=-1)

    @torch.no_grad()
    def score_pure_directions(
        self, seqs_str: List[str], precursors: torch.Tensor, mem: Dict[str, torch.Tensor]
    ) -> Tuple[List[float], List[float]]:
        B = len(seqs_str)
        device = mem["x_c_mem"].device
        encoded = [self.residue_set.encode(self.residue_set.tokenize(s)) if s else [self.eos_idx] for s in seqs_str]
        L_max = max(len(x) for x in encoded)
        pep_fwd = torch.zeros((B, L_max), dtype=torch.long, device=device)
        lens = torch.zeros((B,), dtype=torch.long, device=device)
        for i, e in enumerate(encoded):
            pep_fwd[i, : len(e)] = torch.tensor(e, device=device)
            lens[i] = len(e)
        pep_rev = self.reverse_sequences(pep_fwd, lens)

        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and device.type == "cuda") else nullcontext()
        with ctx:
            h_c = self.forward_stream_states(
                "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_rev, precursors, add_bos=True
            )
            h_n = self.forward_stream_states(
                "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_fwd, precursors, add_bos=True
            )
            lc = self.c_head(h_c)
            ln = self.n_head(h_n)
            # Bug 3 fix: apply phys_kernel before log_softmax in score_pure_directions
            if self.use_phys_kernel and self.phys_kernel is not None:
                mc_seq = F.pad(torch.cumsum(self.res_masses[pep_rev], dim=1), (1, 0), value=0.0)[:, : h_c.shape[1]]
                mn_seq = F.pad(torch.cumsum(self.res_masses[pep_fwd], dim=1), (1, 0), value=0.0)[:, : h_n.shape[1]]
                lc, ln = self.phys_kernel(
                    lc, ln, mc_seq, mn_seq, precursors[:, 0], mem["mz_da"], mem["r_k"], mem["pad_mask"]
                )
            lp_c = torch.log_softmax(lc.float(), dim=-1)
            lp_n = torch.log_softmax(ln.float(), dim=-1)

        eos_col = torch.zeros((B, 1), dtype=pep_fwd.dtype, device=device)
        tc = torch.cat([pep_rev, eos_col], dim=1)
        tn = torch.cat([pep_fwd, eos_col], dim=1)
        for b in range(B):
            L = int(lens[b].item())
            if L < tc.shape[1]:
                tc[b, L] = self.eos_idx
                tn[b, L] = self.eos_idx
        mc = (tc != 0) & (tc != self.eos_idx)
        mn = (tn != 0) & (tn != self.eos_idx)
        sc = (torch.gather(lp_c, -1, tc.unsqueeze(-1)).squeeze(-1) * mc).sum(dim=1).cpu().tolist()
        sn = (torch.gather(lp_n, -1, tn.unsqueeze(-1)).squeeze(-1) * mn).sum(dim=1).cpu().tolist()
        return [float(x) if s else -1e9 for x, s in zip(sc, seqs_str)], [float(x) if s else -1e9 for x, s in zip(sn, seqs_str)]
