"""Exact-math accelerated wrapper for SymDualSpecV3Cross (100% state_dict parity)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_model import MAX_NAR_LEN
from sym_dual_spec_v3_fast_model import SymDualSpecV3Fast


class SymDualSpecV3CrossFast(SymDualSpecV3Fast):
    """Exact state_dict-compatible fast SymDualSpecV3Cross (FP16/BF16/TF32)."""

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
        amp_dtype: Optional[torch.dtype] = None,
        encoder_amp: bool = False,
        ctc_lambda: float = 0.5,
        use_nar: bool = True,
        use_phys_refiner: bool = True,
        use_coord: bool = True,
        use_phys_kernel: bool = True,
        use_grad_ckpt: bool = True,
        merge_cn_decoder: bool = True,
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
            n_nar_layers=0,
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
            amp_dtype=amp_dtype,
            encoder_amp=encoder_amp,
            ctc_lambda=ctc_lambda,
            use_nar=use_nar,
            use_phys_refiner=use_phys_refiner,
            use_coord=use_coord,
            use_phys_kernel=use_phys_kernel,
            use_grad_ckpt=use_grad_ckpt,
            merge_cn_decoder=merge_cn_decoder,
        )
        if self.decoder_mode == "shared":
            self.shared_nar_blocks = None
        else:
            self.c_nar_blocks = None
            self.n_nar_blocks = None
        self.mem_type_emb = nn.Embedding(2, dim_model)
        nn.init.normal_(self.mem_type_emb.weight, std=0.02)

    def _assemble_cross_memory(
        self,
        prec_tok: torch.Tensor,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        nar_mem: Optional[torch.Tensor],
        nar_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
            x_full = torch.cat([(nar_mem + t_nar).to(x_spec.dtype), x_spec], dim=1)
            m_full = torch.cat([nar_mask, m_spec], dim=1)
            return x_full, m_full
        return x_spec, m_spec

    def _run_shared_cn_merged(
        self,
        mem: Dict[str, torch.Tensor],
        peptides_rev: torch.Tensor,
        peptides_fwd: torch.Tensor,
        precursors: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single 2B pass through all 9/9 shared decoder layers over [NAR.detach(), prec, peaks]."""
        yc, ymc, xc, xmc = self._build_stream_inputs(
            "c", mem["x_c_mem"], mem["x_mask"], peptides_rev, precursors, add_bos=True
        )
        yn, ymn, xn, xmn = self._build_stream_inputs(
            "n", mem["x_n_mem"], mem["x_mask"], peptides_fwd, precursors, add_bos=True
        )
        # Split prec_tok back from spec_mem to apply mem_type_emb uniformly
        xc_full, xmc_full = self._assemble_cross_memory(
            xc[:, :1, :], xc[:, 1:, :], xmc[:, 1:], mem["h_nar"], mem["nar_mask"]
        )
        xn_full, xmn_full = self._assemble_cross_memory(
            xn[:, :1, :], xn[:, 1:, :], xmn[:, 1:], mem["h_nar"], mem["nar_mask"]
        )
        h = torch.cat([yc, yn], dim=0)
        y_mask = torch.cat([ymc, ymn], dim=0)
        x_full = torch.cat([xc_full, xn_full], dim=0)
        x_mask_full = torch.cat([xmc_full, xmn_full], dim=0)
        T = h.shape[1]
        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=h.device), diagonal=1)

        for layer in self.shared_layers:
            h = layer(
                h,
                x_full,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=y_mask,
                memory_key_padding_mask=x_mask_full,
                tgt_is_causal=True,
            )
        h = self.shared_final_norm(h)
        return h.chunk(2, dim=0)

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
        y_emb, y_mask, x_raw, m_raw = self._build_stream_inputs(direction, spec_mem, spec_mask, y, p, add_bos=add_bos)
        x_full, x_mask_full = self._assemble_cross_memory(
            x_raw[:, :1, :], x_raw[:, 1:, :], m_raw[:, 1:], nar_mem, nar_mask
        )
        if direction == "c":
            layers, final_norm = (self.shared_layers, self.shared_final_norm) if self.decoder_mode == "shared" else (self.c_layers, self.c_final_norm)
        else:
            layers, final_norm = (self.shared_layers, self.shared_final_norm) if self.decoder_mode == "shared" else (self.n_layers, self.n_final_norm)
        T = y_emb.shape[1]
        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=y_emb.device), diagonal=1)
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
