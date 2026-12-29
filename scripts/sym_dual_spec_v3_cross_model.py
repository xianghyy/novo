"""SymDualSpec-v3-Cross: CrossNovo-exact Memory-Concat NAR + Symmetric Dual-End AR (0 gates).

Strictly aligns with the official CrossNovo source (BEAM-Labs/denovo/CrossNovo):
  1. Cross-Decoder Gradient Blocking:
       - Inside DetachedCTCNARCanvas:
           ctc_logits = ctc_head(h)          (100% pure CTC gradient into NAR backbone)
           h_nar      = out_proj(h.detach()) (AR/Coordinator reads detached draft only)
  2. Unified Memory-Concat Injection across ALL 9/9 Decoder Layers (replaces late LightNARXAttnBlock):
       - memory = cat([h_nar.detach() + type_0, prec_tok + type_1, spec_mem + type_1], dim=1)
       - Every single decoder layer (0..8) jointly attends to BOTH the global bidirectional
         NAR draft AND raw MS/MS peaks in one unified cross-attention softmax.
       - Zero extra LightNARXAttnBlock parameters (only 2-token mem_type_emb = 1,536 params).
  3. Symmetric CTC-AR Balance (default ctc_lambda=0.5, matching CrossNovo converged 0.5:0.5):
       - Avoids the weak ctc_lambda=0.1 starvation where AR gradients dominate the shared encoder.
  4. Preserves all verified SymDualSpecV3 / v2phys fixes (0 gates, 0 SwapBT, 0 magic ratios):
       - Open-step-only dual schedule (rem_L = L - (i+j) >= 2; excludes EOS and mass-locked rem=1)
       - ResidualSharedLatentCoordinator (no joint_head_c/n, strict zero-init res_c/res_n)
       - Unified ChargeAwareExpandedSpectralKernelHead (32 scalars, z>=2/z>=3, min_mz=50 Da)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_model import MAX_NAR_LEN
from sym_dual_spec_v3_model import SymDualSpecV3


class SymDualSpecV3Cross(SymDualSpecV3):
    """CrossNovo-exact memory-concat NAR (all 9/9 decoder layers) + dual-end AR."""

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
        nar_canvas_layers: int = 6,
        nar_dim: int = 768,
        nar_n_head: int = 12,
        nar_dim_ff: int = 2048,
        detach_nar_to_ar: bool = True,
        open_dual_only: bool = True,
        dropout: float = 0.1,
        max_mz: float = 2500.0,
        min_mz: float = 50.0,
        max_charge: int = 10,
        max_nar_len: int = MAX_NAR_LEN,
        use_bf16: bool = True,
        ctc_lambda: float = 0.5,
        use_nar: bool = True,
        use_phys_refiner: bool = True,
        use_coord: bool = True,
        use_phys_kernel: bool = True,
    ) -> None:
        super().__init__(
            residue_set=residue_set,
            fm_ckpt=fm_ckpt,
            decoder_mode=decoder_mode,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            n_nar_layers=0,  # Zero external LightNARXAttnBlocks
            nar_canvas_layers=nar_canvas_layers,
            nar_dim=nar_dim,
            nar_n_head=nar_n_head,
            nar_dim_ff=nar_dim_ff,
            detach_nar_to_ar=detach_nar_to_ar,
            open_dual_only=open_dual_only,
            dropout=dropout,
            max_mz=max_mz,
            min_mz=min_mz,
            max_charge=max_charge,
            max_nar_len=max_nar_len,
            use_bf16=use_bf16,
            ctc_lambda=ctc_lambda,
            use_nar=use_nar,
            use_phys_refiner=use_phys_refiner,
            use_coord=use_coord,
            use_phys_kernel=use_phys_kernel,
        )
        # Drop unused empty ModuleLists created by parent when n_nar_layers=0
        if self.decoder_mode == "shared":
            self.shared_nar_blocks = None
        else:
            self.c_nar_blocks = None
            self.n_nar_blocks = None

        # Tiny 2-token source-type embedding: 0=NAR global draft, 1=MS/MS peak (+ precursor)
        self.mem_type_emb = nn.Embedding(2, dim_model)
        nn.init.normal_(self.mem_type_emb.weight, std=0.02)

    def _assemble_cross_memory(
        self,
        prec_tok: torch.Tensor,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        nar_mem: Optional[torch.Tensor],
        nar_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = spec_mem.shape[0]
        device = spec_mem.device
        t_spec = self.mem_type_emb.weight[1].view(1, 1, -1).to(spec_mem.dtype)
        prec_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
        x_spec = torch.cat([prec_tok, spec_mem], dim=1) + t_spec
        m_spec = torch.cat([prec_mask, spec_mask], dim=1)
        if self.use_nar and nar_mem is not None:
            t_nar = self.mem_type_emb.weight[0].view(1, 1, -1).to(nar_mem.dtype)
            if nar_mask is None:
                nar_mask = torch.zeros((B, nar_mem.shape[1]), dtype=torch.bool, device=device)
            # CrossNovo order: prepend detached NAR draft directly ahead of MS/MS spectrum memory
            x_full = torch.cat([(nar_mem + t_nar).to(x_spec.dtype), x_spec], dim=1)
            m_full = torch.cat([nar_mask, m_spec], dim=1)
            return x_full, m_full
        return x_spec, m_spec

    def forward_stream_states(
        self,
        direction: str,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        nar_mem: Optional[torch.Tensor],
        nar_mask: Optional[torch.Tensor],
        y: Optional[torch.Tensor],
        p: torch.Tensor,
        add_bos: bool = True,
    ) -> torch.Tensor:
        if direction == "c":
            aa_emb_mod, chg_enc, mass_enc, mass_proj = self.c_aa_embed, self.c_charge_encoder, self.c_mass_enc, self.c_mass_proj
            dir_id = 0
            layers, final_norm = (self.shared_layers, self.shared_final_norm) if self.decoder_mode == "shared" else (self.c_layers, self.c_final_norm)
        elif direction == "n":
            aa_emb_mod, chg_enc, mass_enc, mass_proj = self.n_aa_embed, self.n_charge_encoder, self.n_mass_enc, self.n_mass_proj
            dir_id = 1
            layers, final_norm = (self.shared_layers, self.shared_final_norm) if self.decoder_mode == "shared" else (self.n_layers, self.n_final_norm)
        else:
            raise ValueError(f"Unknown direction: {direction}")

        with torch.amp.autocast("cuda", enabled=False):
            masses = self.spec_encoder.peak_encoder.encode_mass(p[:, None, [0]].float())
        masses = masses.to(chg_enc.weight.dtype)
        chg_idx = (p[:, 1].long() - 1).clamp(min=0, max=chg_enc.num_embeddings - 1)
        charges = chg_enc(chg_idx)
        prec_tok = masses + charges[:, None, :]

        x_full, x_mask_full = self._assemble_cross_memory(prec_tok, spec_mem, spec_mask, nar_mem, nar_mask)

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
        for layer in layers:
            h = layer(
                h,
                x_full,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=y_mask,
                memory_key_padding_mask=x_mask_full,
                tgt_is_causal=True,
            )
        return final_norm(h)
