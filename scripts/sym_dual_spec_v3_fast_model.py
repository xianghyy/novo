"""Exact-math accelerated wrapper for SymDualSpecV3 (100% state_dict parity).

Combines:
  - SymDualSpecV2PhysFast speedups (16x KV-reuse coordinator, merged 2B decoder, GPU sampling,
    strict FP32 boundaries on peak_encoder, phys_refiner basis, phys_kernel, and CTC/CE losses)
  - SymDualSpecV3 root-cause fixes:
      1. DetachedCTCNARCanvas (6L d=768 ff=2048, detach strictly between final_norm and out_proj)
      2. Multi-layer NAR cross-decoder attention (n_nar_layers=6 -> decoder layers 3..8)
      3. Open-step-only dual schedule (rem_L = L - (i + j) >= 2, no EOS, no rem=1)
      4. Unified ChargeAwareExpandedSpectralKernelHead + ResidualSharedLatentCoordinator
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fm_in12_dual_stream_v5_model import LightNARXAttnBlock
from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_fast_model import sample_uniform_triangle_schedule_gpu
from sym_dual_spec_v1fix_model import MAX_NAR_LEN
from sym_dual_spec_v2_phys_fast_model import SymDualSpecV2PhysFast
from sym_dual_spec_v3_model import DetachedCTCNARCanvas, sample_open_dual_schedule


def sample_open_dual_schedule_gpu(
    peptides_fwd: torch.Tensor,
    target_lengths: torch.Tensor,
    precursors: torch.Tensor,
    res_masses: torch.Tensor,
    eos_idx: int,
    max_states: Optional[int] = 16,
    eval_mode: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """Pure-GPU vectorized equivalent of sample_open_dual_schedule (rem_L >= 2, zero CPU syncs)."""
    if eval_mode is not None:
        return sample_open_dual_schedule(
            peptides_fwd=peptides_fwd,
            target_lengths=target_lengths,
            precursors=precursors,
            res_masses=res_masses,
            eos_idx=eos_idx,
            max_states=max_states,
            eval_mode=eval_mode,
        )

    B, L_max = peptides_fwd.shape
    device = peptides_fwd.device
    if L_max < 2:
        T = 1
        z_l = torch.zeros((B, T), dtype=torch.long, device=device)
        z_f = torch.zeros((B, T), dtype=torch.float32, device=device)
        return {"idx_c": z_l, "idx_n": z_l.clone(), "mass_c": z_f, "mass_n": z_f.clone(), "delta_m": z_f.clone(), "target_c": z_l.clone(), "target_n": z_l.clone()}

    max_open_t = L_max - 1
    T = min(max_open_t, max_states) if max_states is not None else max_open_t
    lens = target_lengths.long().clamp(min=0, max=L_max)
    valid_b = lens >= 2  # Non-trivial open dual steps exist iff L >= 2

    pos = torch.arange(L_max, device=device).unsqueeze(0)
    tok_m = res_masses[peptides_fwd].float().masked_fill(pos >= lens.unsqueeze(1), 0.0)
    pref_n = F.pad(torch.cumsum(tok_m, dim=1), (1, 0), value=0.0)

    rev_pos = (lens.unsqueeze(1) - 1 - pos).clamp(min=0)
    pep_rev = torch.gather(peptides_fwd, 1, rev_pos).masked_fill(pos >= lens.unsqueeze(1), 0)
    rev_m = res_masses[pep_rev].float().masked_fill(pos >= lens.unsqueeze(1), 0.0)
    pref_c = F.pad(torch.cumsum(rev_m, dim=1), (1, 0), value=0.0)

    # max_k = L - 2 => depths in [0, max_k] => rem_L = L - depth >= 2 strictly!
    max_k = (lens - 2).clamp(min=0).unsqueeze(1).to(torch.float64)
    u_k = torch.rand((B, T), device=device, dtype=torch.float64)
    depths = torch.floor(u_k * (max_k + 1.0)).long()
    depths[:, 0] = 0  # Always cover step-0 (i_n=0, j_c=0) parity state
    u_i = torch.rand((B, T), device=device, dtype=torch.float64)
    idx_n = torch.floor(u_i * (depths.to(torch.float64) + 1.0)).long()
    idx_c = depths - idx_n

    idx_n = torch.where(valid_b.unsqueeze(1), idx_n, torch.zeros_like(idx_n))
    idx_c = torch.where(valid_b.unsqueeze(1), idx_c, torch.zeros_like(idx_c))

    mass_n = torch.gather(pref_n, 1, idx_n)
    mass_c = torch.gather(pref_c, 1, idx_c)
    target_m = (precursors[:, 0].float() - H2O_MASS).clamp(min=0.0).unsqueeze(1)
    delta_m = (target_m - (mass_n + mass_c)).clamp(min=0.0)

    t_n_pos = idx_n.clamp(min=0, max=max(0, L_max - 1))
    t_c_pos = (lens.unsqueeze(1) - 1 - idx_c).clamp(min=0, max=max(0, L_max - 1))
    target_n = torch.where(valid_b.unsqueeze(1), torch.gather(peptides_fwd, 1, t_n_pos), torch.zeros_like(idx_n))
    target_c = torch.where(valid_b.unsqueeze(1), torch.gather(peptides_fwd, 1, t_c_pos), torch.zeros_like(idx_c))
    mass_n = torch.where(valid_b.unsqueeze(1), mass_n, torch.zeros_like(mass_n))
    mass_c = torch.where(valid_b.unsqueeze(1), mass_c, torch.zeros_like(mass_c))
    delta_m = torch.where(valid_b.unsqueeze(1), delta_m, torch.zeros_like(delta_m))

    return {
        "idx_c": idx_c,
        "idx_n": idx_n,
        "mass_c": mass_c,
        "mass_n": mass_n,
        "delta_m": delta_m,
        "target_c": target_c,
        "target_n": target_n,
    }


class SymDualSpecV3Fast(SymDualSpecV2PhysFast):
    """Exact state_dict-compatible accelerated SymDualSpecV3 (FP16/BF16/TF32)."""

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
        n_nar_layers: int = 6,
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
        ctc_lambda: float = 0.1,
        use_nar: bool = True,
        use_phys_refiner: bool = True,
        use_coord: bool = True,
        use_phys_kernel: bool = True,
        use_grad_ckpt: bool = True,
        merge_cn_decoder: bool = True,
    ) -> None:
        if not (0 <= n_nar_layers <= decoder_layers):
            raise ValueError(f"n_nar_layers={n_nar_layers} must be in [0, {decoder_layers}]")
        super().__init__(
            residue_set=residue_set,
            fm_ckpt=fm_ckpt,
            decoder_mode=decoder_mode,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            n_nar_layers=n_nar_layers,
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
        self.detach_nar_to_ar = bool(detach_nar_to_ar)
        self.open_dual_only = bool(open_dual_only)
        self.nar_canvas_layers = int(nar_canvas_layers)
        self.nar_dim = int(nar_dim)
        self.nar_n_head = int(nar_n_head)
        self.nar_dim_ff = int(nar_dim_ff)

        if self.use_nar:
            self.nar_canvas = DetachedCTCNARCanvas(
                vocab_size=self.vocab_size,
                dim_spec=dim_model,
                dim_nar=nar_dim,
                n_head=nar_n_head,
                dim_ff=nar_dim_ff,
                n_layers=nar_canvas_layers,
                max_nar_len=max_nar_len,
                max_charge=max_charge,
                dropout=dropout,
                detach_nar_to_ar=self.detach_nar_to_ar,
            )
            if self.decoder_mode == "shared":
                self.shared_nar_blocks = nn.ModuleList(
                    [LightNARXAttnBlock(dim_model=dim_model, n_head=n_head, dim_ff=768, dropout=dropout) for _ in range(n_nar_layers)]
                )
            else:
                self.c_nar_blocks = nn.ModuleList(
                    [LightNARXAttnBlock(dim_model=dim_model, n_head=n_head, dim_ff=768, dropout=dropout) for _ in range(n_nar_layers)]
                )
                self.n_nar_blocks = nn.ModuleList(
                    [LightNARXAttnBlock(dim_model=dim_model, n_head=n_head, dim_ff=768, dropout=dropout) for _ in range(n_nar_layers)]
                )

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
        device = peptides_rev.device

        if self.merge_cn_decoder:
            h_c_all, h_n_all = self._run_shared_cn_merged(mem, peptides_rev, peptides_fwd, precursors)
        else:
            h_c_all = self.forward_stream_states(
                "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], peptides_rev, precursors, add_bos=True
            )
            h_n_all = self.forward_stream_states(
                "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], peptides_fwd, precursors, add_bos=True
            )

        logits_c_pure = self.c_head(h_c_all)
        logits_n_pure = self.n_head(h_n_all)
        mc_seq = F.pad(torch.cumsum(self.res_masses[peptides_rev], dim=1), (1, 0), value=0.0)[:, : h_c_all.shape[1]]
        mn_seq = F.pad(torch.cumsum(self.res_masses[peptides_fwd], dim=1), (1, 0), value=0.0)[:, : h_n_all.shape[1]]
        logits_c_pure, logits_n_pure = self._apply_phys_kernel_fp32(
            logits_c_pure, logits_n_pure, mc_seq, mn_seq, precursors, mem
        )

        # GPU-vectorized EOS insertion on pure heads
        eos_col = torch.zeros((B, 1), dtype=peptides_rev.dtype, device=device)
        targets_c_pure = torch.cat([peptides_rev, eos_col], dim=1)
        targets_n_pure = torch.cat([peptides_fwd, eos_col], dim=1)
        pos_eos = target_lengths.long().unsqueeze(1).clamp(min=0, max=targets_c_pure.shape[1] - 1)
        eos_val = torch.full_like(pos_eos, self.eos_idx, dtype=peptides_rev.dtype)
        targets_c_pure.scatter_(1, pos_eos, eos_val)
        targets_n_pure.scatter_(1, pos_eos, eos_val)

        max_states = 16 if eval_mode is None else None
        if self.open_dual_only:
            sched = sample_open_dual_schedule_gpu(
                peptides_fwd=peptides_fwd,
                target_lengths=target_lengths,
                precursors=precursors,
                res_masses=self.res_masses,
                eos_idx=self.eos_idx,
                max_states=max_states,
                eval_mode=eval_mode,
            )
        else:
            sched = sample_uniform_triangle_schedule_gpu(
                peptides_fwd=peptides_fwd,
                target_lengths=target_lengths,
                precursors=precursors,
                res_masses=self.res_masses,
                eos_idx=self.eos_idx,
                max_states=max_states,
                eval_mode=eval_mode,
            )
        T = sched["idx_c"].shape[1]
        b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, T)
        h_c_sel = h_c_all[b_idx, sched["idx_c"]]
        h_n_sel = h_n_all[b_idx, sched["idx_n"]]

        logits_c_dual, logits_n_dual = self._run_meeting_fast(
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

    def compute_loss(
        self,
        out: Dict[str, torch.Tensor],
        precursors: Optional[torch.Tensor] = None,
        target_lengths: Optional[torch.Tensor] = None,
        swap_weight: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast("cuda", enabled=False):
            tl = target_lengths if target_lengths is not None else out["target_lengths"]
            peptides_fwd = out["peptides_fwd"]
            ctc_loss = self.compute_ctc_loss(out["nar_ctc_logits"], peptides_fwd, tl)

            lcp, tcp = out["logits_c_pure"].float(), out["targets_c_pure"]
            lnp, tnp = out["logits_n_pure"].float(), out["targets_n_pure"]
            lcd, tcd = out["logits_c_dual"].float(), out["targets_c_dual"]
            lnd, tnd = out["logits_n_dual"].float(), out["targets_n_dual"]

            vp = tcp != 0
            vpn = tnp != 0
            vd = tcd != 0
            ce_cp = F.cross_entropy(lcp[vp], tcp[vp]) if vp.any() else torch.zeros((), dtype=torch.float32, device=lcp.device)
            ce_np = F.cross_entropy(lnp[vpn], tnp[vpn]) if vpn.any() else torch.zeros((), dtype=torch.float32, device=lnp.device)
            ce_cd = F.cross_entropy(lcd[vd], tcd[vd]) if vd.any() else torch.zeros((), dtype=torch.float32, device=lcd.device)
            ce_nd = F.cross_entropy(lnd[vd], tnd[vd]) if vd.any() else torch.zeros((), dtype=torch.float32, device=lnd.device)

            ce_sum = ce_cp + ce_np + ce_cd + ce_nd
            total = (1.0 - self.ctc_lambda) * ce_sum + (self.ctc_lambda * ctc_loss if self.use_nar else 0.0)
            return total, {
                "cp": float(ce_cp.item()),
                "np": float(ce_np.item()),
                "cd": float(ce_cd.item()),
                "nd": float(ce_nd.item()),
                "ctc": float(ctc_loss.item()),
            }
