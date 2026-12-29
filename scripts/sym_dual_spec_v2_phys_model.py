"""SymDualSpec-v2-Phys: First-principles gate-free fixes on top of SymDualSpec (v1fix).

Strict minimal diff vs SymDualSpec (v1fix), keeping n_peaks=200/400, beam=5, 0 gates,
0 SwapBT, 0 hand-picked prefix corruption ratios:

  1. ResidualSharedLatentCoordinator:
       - Removes separate randomly initialized joint_head_c / joint_head_n.
       - Zero-initializes res_c / res_n so at step 0:
           dual_logits == pure_logits (exact machine precision).
       - Dual and pure share the exact same output head space (c_head / n_head).

  2. Unified train/eval physics kernel (pure & dual both pass through phys_kernel):
       - Eliminates v1fix mismatch where pure skipped phys_kernel during training
         but applied it inside score_pure_directions during evaluation.

  3. ChargeAwareExpandedSpectralKernelHead (32 learnable scalars, 0 gates):
       - C-stream (8 ch): y1+, y2+(z>=2), y3+(z>=3), y1+-H2O, y1+-NH3,
                          comp_b1+, comp_b2+(z>=2), comp_b3+(z>=3)
       - N-stream (8 ch): b1+, b2+(z>=2), b3+(z>=3), a1+(b-CO), b1+-H2O,
                          comp_y1+, comp_y2+(z>=2), comp_y3+(z>=3)
       - Enforces exact charge conservation (c_f <= z) and detector floor (mu >= min_mz).
       - Excludes non-alpha N-term modification tokens from peptide-bond fragment scoring.
       - All weights start at 0.0; data learns exact HCD ion strengths without hard gates.

Note on decoder residual_m:
  Forward single-stream causal states (h_c_all, h_n_all) remain strictly causal in their
  own stream (residual_m = target_m - m_self) so one parallel pass serves all triangle
  meeting states (i, j) identically at train and eval. Exact meeting remaining mass
  delta_m = max(0, target_m - m_c - m_n) is fed into ResidualSharedLatentCoordinator.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fm_in12_dual_stream_v3_model import (
    PROTON_MASS,
    SharedCoordLayer,
    sample_uniform_triangle_schedule,
)
from fm_in12_esm35m_model import FourierMassEncoder
from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_model import MAX_NAR_LEN, SymDualSpec

# Exact monoisotopic neutral-loss / a-ion mass deltas (Da)
NH3_MASS = 17.02654910112
CO_MASS = 27.99491461957


class ChargeAwareExpandedSpectralKernelHead(nn.Module):
    """Gate-free Bayesian physical fragment-ion Gaussian kernel log-likelihood (32 scalars).

    Enforces:
      - Exact charge conservation: 2+ channels active iff z >= 2; 3+ channels active iff z >= 3.
      - Exact detector floor: only theoretical ions with mu >= min_mz enter score and centering.
      - Exact N-term modification exclusion via valid_aa_mask.
    """

    N_CHANNELS = 8
    # Channel charge requirements: 1 -> always valid, 2 -> z >= 2, 3 -> z >= 3
    CHG_REQ_C = (1, 2, 3, 1, 1, 1, 2, 3)  # y1, y2, y3, y1-H2O, y1-NH3, cb1, cb2, cb3
    CHG_REQ_N = (1, 2, 3, 1, 1, 1, 2, 3)  # b1, b2, b3, a1, b1-H2O, cy1, cy2, cy3

    def __init__(
        self,
        res_masses: torch.Tensor,
        vocab_size: int,
        valid_aa_mask: torch.Tensor,
        min_mz: float = 50.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.min_mz = float(min_mz)
        self.register_buffer("res_masses", res_masses.clone(), persistent=False)
        self.register_buffer("valid_aa_mask", valid_aa_mask.clone(), persistent=False)
        self.log_sigma_c = nn.Parameter(torch.full((self.N_CHANNELS,), math.log(0.025)))
        self.log_sigma_n = nn.Parameter(torch.full((self.N_CHANNELS,), math.log(0.025)))
        self.w_c = nn.Parameter(torch.zeros(self.N_CHANNELS))
        self.w_n = nn.Parameter(torch.zeros(self.N_CHANNELS))

    def _score_channels_chunked(
        self,
        theo_ions: torch.Tensor,
        mz_da: torch.Tensor,
        r_k: torch.Tensor,
        pad_mask: torch.Tensor,
        charge_ge2: torch.Tensor,
        charge_ge3: torch.Tensor,
        has_z2: bool,
        has_z3: bool,
        log_sigma: torch.Tensor,
        weights: torch.Tensor,
        chg_reqs: Tuple[int, ...],
        t_chunk: int = 16,
    ) -> torch.Tensor:
        B, T, V, C = theo_ions.shape
        Lp = mz_da.shape[1]
        sigma = torch.exp(log_sigma.clamp(min=math.log(0.005), max=math.log(0.2)))
        inv_sigma = (1.0 / sigma).view(C)
        r_clean = r_k.float().masked_fill(pad_mask, 0.0).view(B, 1, 1, Lp)
        mz_exp = mz_da.float().view(B, 1, 1, Lp)
        aa_m = self.valid_aa_mask.view(1, 1, V)
        z2_f = charge_ge2.float().view(B, 1, 1)
        z3_f = charge_ge3.float().view(B, 1, 1)

        def _eval_chunk(
            ions_c: torch.Tensor,
            mz_e: torch.Tensor,
            r_c: torch.Tensor,
            inv_s: torch.Tensor,
            w: torch.Tensor,
        ) -> torch.Tensor:
            acc = torch.zeros((B, ions_c.shape[1], V), dtype=torch.float32, device=ions_c.device)
            for ch in range(C):
                req = chg_reqs[ch]
                if req == 2 and not has_z2:
                    continue
                if req == 3 and not has_z3:
                    continue
                mu = ions_c[:, :, :, ch].unsqueeze(-1)  # (B, tc, V, 1)
                valid_ion = (mu >= self.min_mz).float().squeeze(-1)
                diff = (mz_e - mu) * inv_s[ch]
                kern = torch.exp(-0.5 * (diff * diff)) * r_c
                phi = torch.log(1e-4 + kern.sum(dim=-1)) * valid_ion
                eff_m = aa_m * valid_ion
                denom = eff_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
                mean_phi = (phi * eff_m).sum(dim=-1, keepdim=True) / denom
                phi_centered = (phi - mean_phi) * eff_m
                if req == 2:
                    phi_centered = phi_centered * z2_f
                elif req == 3:
                    phi_centered = phi_centered * z3_f
                acc = acc + w[ch].float() * phi_centered
            return acc

        chunks_out = []
        use_ckpt = self.training and torch.is_grad_enabled()
        for t0 in range(0, T, t_chunk):
            t1 = min(T, t0 + t_chunk)
            ions_sl = theo_ions[:, t0:t1, :, :]
            if use_ckpt:
                chunks_out.append(
                    checkpoint(_eval_chunk, ions_sl, mz_exp, r_clean, inv_sigma, weights, use_reentrant=False)
                )
            else:
                chunks_out.append(_eval_chunk(ions_sl, mz_exp, r_clean, inv_sigma, weights))
        return torch.cat(chunks_out, dim=1)

    def forward(
        self,
        logits_c: torch.Tensor,
        logits_n: torch.Tensor,
        mass_c: torch.Tensor,
        mass_n: torch.Tensor,
        prec_mass: torch.Tensor,
        prec_charge: torch.Tensor,
        mz_da: torch.Tensor,
        r_k: torch.Tensor,
        pad_mask: torch.Tensor,
        t_chunk: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, V = logits_c.shape
        rm = self.res_masses.float().view(1, 1, V)
        mc_neut = mass_c.float().unsqueeze(-1) + H2O_MASS + rm
        mn_neut = mass_n.float().unsqueeze(-1) + rm
        mp = prec_mass.float().view(B, 1, 1)

        charge_ge2 = prec_charge >= 1.5
        charge_ge3 = prec_charge >= 2.5
        has_z2 = bool(charge_ge2.any().item())
        has_z3 = bool(charge_ge3.any().item())

        # C-stream: y1+, y2+, y3+, y1+-H2O, y1+-NH3, comp_b1+, comp_b2+, comp_b3+
        y1 = mc_neut + PROTON_MASS
        y2 = 0.5 * (mc_neut + 2.0 * PROTON_MASS)
        y3 = (mc_neut + 3.0 * PROTON_MASS) / 3.0
        y1_h2o = (mc_neut - H2O_MASS) + PROTON_MASS
        y1_nh3 = (mc_neut - NH3_MASS) + PROTON_MASS
        comp_b_neut = mp - mc_neut
        cb1 = comp_b_neut + PROTON_MASS
        cb2 = 0.5 * (comp_b_neut + 2.0 * PROTON_MASS)
        cb3 = (comp_b_neut + 3.0 * PROTON_MASS) / 3.0
        ions_c = torch.stack([y1, y2, y3, y1_h2o, y1_nh3, cb1, cb2, cb3], dim=-1)

        # N-stream: b1+, b2+, b3+, a1+(b-CO), b1+-H2O, comp_y1+, comp_y2+, comp_y3+
        b1 = mn_neut + PROTON_MASS
        b2 = 0.5 * (mn_neut + 2.0 * PROTON_MASS)
        b3 = (mn_neut + 3.0 * PROTON_MASS) / 3.0
        a1 = (mn_neut - CO_MASS) + PROTON_MASS
        b1_h2o = (mn_neut - H2O_MASS) + PROTON_MASS
        comp_y_neut = mp - mn_neut
        cy1 = comp_y_neut + PROTON_MASS
        cy2 = 0.5 * (comp_y_neut + 2.0 * PROTON_MASS)
        cy3 = (comp_y_neut + 3.0 * PROTON_MASS) / 3.0
        ions_n = torch.stack([b1, b2, b3, a1, b1_h2o, cy1, cy2, cy3], dim=-1)

        delta_c = self._score_channels_chunked(
            ions_c, mz_da, r_k, pad_mask, charge_ge2, charge_ge3, has_z2, has_z3,
            self.log_sigma_c, self.w_c, self.CHG_REQ_C, t_chunk=t_chunk,
        )
        delta_n = self._score_channels_chunked(
            ions_n, mz_da, r_k, pad_mask, charge_ge2, charge_ge3, has_z2, has_z3,
            self.log_sigma_n, self.w_n, self.CHG_REQ_N, t_chunk=t_chunk,
        )
        return logits_c + delta_c.to(logits_c.dtype), logits_n + delta_n.to(logits_n.dtype)


class ResidualSharedLatentCoordinator(nn.Module):
    """Gate-free 384-d residual coordinator sharing output heads with pure streams.

    Removes separate joint_head_c / joint_head_n and strictly zero-initializes res_c / res_n,
    so at initialization:
      u_c == h_c, u_n == h_n  =>  c_head(u_c) == c_head(h_c), n_head(u_n) == n_head(h_n).
    """

    def __init__(
        self,
        dim_model: int = 768,
        dim_coord: int = 384,
        n_head: int = 8,
        dim_ff: int = 1024,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj_c = nn.Linear(dim_model, dim_coord)
        self.proj_n = nn.Linear(dim_model, dim_coord)
        self.proj_nar = nn.Linear(dim_model, dim_coord)
        self.proj_spec = nn.Linear(dim_model, dim_coord)

        self.rem_mass_enc = FourierMassEncoder(dim_model=128)
        self.rem_proj = nn.Sequential(
            nn.Linear(128, dim_coord),
            nn.GELU(),
            nn.Linear(dim_coord, dim_coord),
        )
        self.role_emb = nn.Embedding(4, dim_coord)
        self.layers = nn.ModuleList(
            [SharedCoordLayer(dim_model=dim_coord, n_head=n_head, dim_ff=dim_ff, dropout=dropout) for _ in range(n_layers)]
        )
        self.res_c = nn.Linear(dim_coord, dim_model)
        self.res_n = nn.Linear(dim_coord, dim_model)
        # Strict zero-init: guarantees exact step-0 equivalence to pure single-end logits
        nn.init.zeros_(self.res_c.weight)
        nn.init.zeros_(self.res_c.bias)
        nn.init.zeros_(self.res_n.weight)
        nn.init.zeros_(self.res_n.bias)

    def forward(
        self,
        h_c: torch.Tensor,
        h_n: torch.Tensor,
        delta_m: torch.Tensor,
        h_nar: torch.Tensor,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        log_r_mem: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h_c.shape
        N = B * T
        K_nar = h_nar.shape[1]
        Dc = self.proj_c.out_features

        e_rem = self.rem_proj(self.rem_mass_enc(delta_m.unsqueeze(-1)).to(self.rem_proj[0].weight.dtype)).to(h_c.dtype)
        c_tok = self.proj_c(h_c).reshape(N, 1, Dc) + self.role_emb.weight[0].view(1, 1, Dc).to(h_c.dtype)
        n_tok = self.proj_n(h_n).reshape(N, 1, Dc) + self.role_emb.weight[1].view(1, 1, Dc).to(h_c.dtype)
        m_tok = e_rem.reshape(N, 1, Dc) + self.role_emb.weight[2].view(1, 1, Dc).to(h_c.dtype)
        nar_c = self.proj_nar(h_nar)
        nar_tok = (
            nar_c.unsqueeze(1).expand(B, T, K_nar, Dc).reshape(N, K_nar, Dc)
            + self.role_emb.weight[3].view(1, 1, Dc).to(h_c.dtype)
        )
        tokens = torch.cat([c_tok, n_tok, m_tok, nar_tok], dim=1)

        Lp = spec_mem.shape[1]
        sm_c = self.proj_spec(spec_mem)
        sm_exp = sm_c.unsqueeze(1).expand(B, T, Lp, Dc).reshape(N, Lp, Dc)
        msk_exp = spec_mask.unsqueeze(1).expand(B, T, Lp).reshape(N, Lp)
        lr_exp = log_r_mem.unsqueeze(1).expand(B, T, Lp).reshape(N, Lp)

        for layer in self.layers:
            if self.training and torch.is_grad_enabled():
                tokens = checkpoint(layer, tokens, sm_exp, msk_exp, lr_exp, use_reentrant=False)
            else:
                tokens = layer(tokens, sm_exp, msk_exp, lr_exp)

        u_c = h_c + self.res_c(tokens[:, 0, :].view(B, T, Dc)).to(h_c.dtype)
        u_n = h_n + self.res_n(tokens[:, 1, :].view(B, T, Dc)).to(h_n.dtype)
        return u_c, u_n


class SymDualSpecV2Phys(SymDualSpec):
    """SymDualSpec with Residual Meeting + Unified Charge-Aware Physics Kernel (0 gates)."""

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
            ctc_lambda=ctc_lambda,
            use_nar=use_nar,
            use_phys_refiner=use_phys_refiner,
            use_coord=use_coord,
            use_phys_kernel=use_phys_kernel,
        )
        # Swap in ResidualSharedLatentCoordinator (removes separate joint_head_c/n)
        if self.use_coord:
            self.meeting = ResidualSharedLatentCoordinator(
                dim_model=dim_model, dim_coord=384, n_head=8, dim_ff=1024, n_layers=2, dropout=dropout
            )
            if not self.use_nar:
                for p in self.meeting.proj_nar.parameters():
                    p.requires_grad = False
        # Swap in ChargeAwareExpandedSpectralKernelHead (32 scalars, charge conservation + min_mz floor)
        if self.use_phys_kernel:
            self.phys_kernel = ChargeAwareExpandedSpectralKernelHead(
                res_masses=self.res_masses,
                vocab_size=self.vocab_size,
                valid_aa_mask=self.valid_aa_mask,
                min_mz=min_mz,
            )

    def _apply_phys_kernel(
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
            return self.phys_kernel(
                logits_c,
                logits_n,
                mass_c,
                mass_n,
                precursors[:, 0],
                precursors[:, 1],
                mem["mz_da"],
                mem["r_k"],
                mem["pad_mask"],
                t_chunk=t_chunk,
            )
        return logits_c, logits_n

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
            u_c, u_n = self.meeting(
                h_c, h_n, delta_m, h_nar_in, mem["x_phys"], mem["x_mask"], mem["log_r_aug"]
            )
        else:
            u_c, u_n = h_c, h_n
        # Shared output heads: strictly same logit space as pure streams
        logits_c = self.c_head(u_c)
        logits_n = self.n_head(u_n)
        return self._apply_phys_kernel(logits_c, logits_n, mass_c, mass_n, precursors, mem)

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

        # Unified physics kernel: pure streams now pass through phys_kernel during training too
        logits_c_pure = self.c_head(h_c_all)
        logits_n_pure = self.n_head(h_n_all)
        mc_seq = F.pad(torch.cumsum(self.res_masses[peptides_rev], dim=1), (1, 0), value=0.0)[:, : h_c_all.shape[1]]
        mn_seq = F.pad(torch.cumsum(self.res_masses[peptides_fwd], dim=1), (1, 0), value=0.0)[:, : h_n_all.shape[1]]
        logits_c_pure, logits_n_pure = self._apply_phys_kernel(
            logits_c_pure, logits_n_pure, mc_seq, mn_seq, precursors, mem
        )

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
            mc_seq = F.pad(torch.cumsum(self.res_masses[pep_rev], dim=1), (1, 0), value=0.0)[:, : h_c.shape[1]]
            mn_seq = F.pad(torch.cumsum(self.res_masses[pep_fwd], dim=1), (1, 0), value=0.0)[:, : h_n.shape[1]]
            lc, ln = self._apply_phys_kernel(lc, ln, mc_seq, mn_seq, precursors, mem)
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
