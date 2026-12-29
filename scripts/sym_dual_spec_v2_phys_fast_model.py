"""Exact-math accelerated wrapper for SymDualSpecV2Phys (100% state_dict parity).

Reuses SymDualSpecFast optimizations:
  - 16x KV-reuse in Coordinator cross-attention (_fast_coord_layer_forward)
  - GPU-vectorized reverse_sequences, EOS scatter, and triangle sampling (0 host syncs)
  - Merged 2B single pass through shared 9L Decoder
  - Strict FP32 boundaries on peak_encoder, phys_refiner basis, phys_kernel, and losses

Applies SymDualSpecV2Phys changes identically:
  - ResidualSharedLatentCoordinator (no joint_head_c/n, strict zero-init res_c/res_n)
  - Unified ChargeAwareExpandedSpectralKernelHead (32 scalars, z>=2 / z>=3, min_mz=50 Da)
    applied to BOTH pure and dual logits during BOTH training and evaluation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_fast_model import (
    SymDualSpecFast,
    _fast_coord_layer_forward,
    sample_uniform_triangle_schedule_gpu,
)
from sym_dual_spec_v1fix_model import MAX_NAR_LEN
from sym_dual_spec_v2_phys_model import (
    ChargeAwareExpandedSpectralKernelHead,
    ResidualSharedLatentCoordinator,
)


class SymDualSpecV2PhysFast(SymDualSpecFast):
    """Exact state_dict-compatible fast SymDualSpecV2Phys (FP16/BF16/TF32)."""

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
        if self.use_coord:
            self.meeting = ResidualSharedLatentCoordinator(
                dim_model=dim_model, dim_coord=384, n_head=8, dim_ff=1024, n_layers=2, dropout=dropout
            )
            if not self.use_nar:
                for p in self.meeting.proj_nar.parameters():
                    p.requires_grad = False
        if self.use_phys_kernel:
            self.phys_kernel = ChargeAwareExpandedSpectralKernelHead(
                res_masses=self.res_masses,
                vocab_size=self.vocab_size,
                valid_aa_mask=self.valid_aa_mask,
                min_mz=min_mz,
            )

    def _apply_phys_kernel_fp32(
        self,
        logits_c: torch.Tensor,
        logits_n: torch.Tensor,
        mass_c: torch.Tensor,
        mass_n: torch.Tensor,
        precursors: torch.Tensor,
        mem: Dict[str, torch.Tensor],
        t_chunk: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_phys_kernel and self.phys_kernel is not None:
            with torch.amp.autocast("cuda", enabled=False):
                return self.phys_kernel(
                    logits_c.float(),
                    logits_n.float(),
                    mass_c.float(),
                    mass_n.float(),
                    precursors[:, 0].float(),
                    precursors[:, 1].float(),
                    mem["mz_da"].float(),
                    mem["r_k"].float(),
                    mem["pad_mask"],
                    t_chunk=t_chunk,
                )
        return logits_c, logits_n

    def _run_meeting_fast(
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
            m = self.meeting
            h_nar_in = mem["h_nar"]
            if h_nar_in is None:
                h_nar_in = torch.zeros((h_c.shape[0], 1, h_c.shape[2]), dtype=h_c.dtype, device=h_c.device)

            B, T, _ = h_c.shape
            N = B * T
            K_nar = h_nar_in.shape[1]
            Dc = m.proj_c.out_features

            with torch.amp.autocast("cuda", enabled=False):
                rm_feat = m.rem_mass_enc(delta_m.float().unsqueeze(-1))
            rm_dt = (
                torch.get_autocast_dtype("cuda")
                if (rm_feat.is_cuda and torch.is_autocast_enabled("cuda"))
                else m.rem_proj[0].weight.dtype
            )
            e_rem = m.rem_proj(rm_feat.to(rm_dt)).to(h_c.dtype)
            c_tok = m.proj_c(h_c).reshape(N, 1, Dc) + m.role_emb.weight[0].view(1, 1, Dc).to(h_c.dtype)
            n_tok = m.proj_n(h_n).reshape(N, 1, Dc) + m.role_emb.weight[1].view(1, 1, Dc).to(h_c.dtype)
            m_tok = e_rem.reshape(N, 1, Dc) + m.role_emb.weight[2].view(1, 1, Dc).to(h_c.dtype)
            nar_c = m.proj_nar(h_nar_in)
            nar_tok = (
                nar_c.unsqueeze(1).expand(B, T, K_nar, Dc).reshape(N, K_nar, Dc)
                + m.role_emb.weight[3].view(1, 1, Dc).to(h_c.dtype)
            )
            tokens = torch.cat([c_tok, n_tok, m_tok, nar_tok], dim=1)

            sm_c = m.proj_spec(mem["x_phys"])
            spec_mask = mem["x_mask"]
            log_r_mem = mem["log_r_aug"]

            for layer in m.layers:
                if self.use_grad_ckpt and m.training and torch.is_grad_enabled():
                    tokens = checkpoint(
                        _fast_coord_layer_forward, layer, tokens, sm_c, spec_mask, log_r_mem, B, T, use_reentrant=False
                    )
                else:
                    tokens = _fast_coord_layer_forward(layer, tokens, sm_c, spec_mask, log_r_mem, B, T)

            u_c = h_c + m.res_c(tokens[:, 0, :].view(B, T, Dc)).to(h_c.dtype)
            u_n = h_n + m.res_n(tokens[:, 1, :].view(B, T, Dc)).to(h_n.dtype)
        else:
            u_c, u_n = h_c, h_n

        # Shared output heads: strictly same logit space as pure streams
        logits_c = self.c_head(u_c)
        logits_n = self.n_head(u_n)
        return self._apply_phys_kernel_fp32(logits_c, logits_n, mass_c, mass_n, precursors, mem)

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

        # Unified physics kernel on BOTH pure and dual logits during training
        logits_c_pure = self.c_head(h_c_all)
        logits_n_pure = self.n_head(h_n_all)
        mc_seq = F.pad(torch.cumsum(self.res_masses[peptides_rev], dim=1), (1, 0), value=0.0)[:, : h_c_all.shape[1]]
        mn_seq = F.pad(torch.cumsum(self.res_masses[peptides_fwd], dim=1), (1, 0), value=0.0)[:, : h_n_all.shape[1]]
        logits_c_pure, logits_n_pure = self._apply_phys_kernel_fp32(
            logits_c_pure, logits_n_pure, mc_seq, mn_seq, precursors, mem
        )

        # GPU-vectorized EOS insertion (0 host syncs)
        eos_col = torch.zeros((B, 1), dtype=peptides_rev.dtype, device=device)
        targets_c_pure = torch.cat([peptides_rev, eos_col], dim=1)
        targets_n_pure = torch.cat([peptides_fwd, eos_col], dim=1)
        pos_eos = target_lengths.long().unsqueeze(1).clamp(min=0, max=targets_c_pure.shape[1] - 1)
        eos_val = torch.full_like(pos_eos, self.eos_idx, dtype=peptides_rev.dtype)
        targets_c_pure.scatter_(1, pos_eos, eos_val)
        targets_n_pure.scatter_(1, pos_eos, eos_val)

        max_states = 16 if eval_mode is None else None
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

        with self._amp_ctx(device.type == "cuda"):
            h_c = self.forward_stream_states(
                "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_rev, precursors, add_bos=True
            )
            h_n = self.forward_stream_states(
                "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_fwd, precursors, add_bos=True
            )
            lc = self.c_head(h_c)
            ln = self.n_head(h_n)
            mc_seq = F.pad(torch.cumsum(self.res_masses[pep_rev], dim=1), (1, 0), value=0.0)[:, : h_c.shape[1]]
            mn_seq = F.pad(torch.cumsum(self.res_masses[pep_fwd], dim=1), (1, 0), value=0.0)[:, : h_n.shape[1]]
            lc, ln = self._apply_phys_kernel_fp32(lc, ln, mc_seq, mn_seq, precursors, mem)
            lp_c = torch.log_softmax(lc.float(), dim=-1)
            lp_n = torch.log_softmax(ln.float(), dim=-1)

        eos_col = torch.zeros((B, 1), dtype=pep_fwd.dtype, device=device)
        tc = torch.cat([pep_rev, eos_col], dim=1)
        tn = torch.cat([pep_fwd, eos_col], dim=1)
        pos_eos = lens.unsqueeze(1).clamp(min=0, max=tc.shape[1] - 1)
        eos_val = torch.full_like(pos_eos, self.eos_idx, dtype=pep_fwd.dtype)
        tc.scatter_(1, pos_eos, eos_val)
        tn.scatter_(1, pos_eos, eos_val)
        mc = (tc != 0) & (tc != self.eos_idx)
        mn = (tn != 0) & (tn != self.eos_idx)
        sc = (torch.gather(lp_c, -1, tc.unsqueeze(-1)).squeeze(-1) * mc).sum(dim=1).cpu().tolist()
        sn = (torch.gather(lp_n, -1, tn.unsqueeze(-1)).squeeze(-1) * mn).sum(dim=1).cpu().tolist()
        return [float(x) if s else -1e9 for x, s in zip(sc, seqs_str)], [float(x) if s else -1e9 for x, s in zip(sn, seqs_str)]
