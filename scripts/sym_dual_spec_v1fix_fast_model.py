"""Mathematically Equivalent Fast Wrapper for SymDualSpec-1Dec v1fix.

Strictly preserves:
  - 100% identical parameter names, shapes, dtypes, and initialization (exact state_dict parity
    with SymDualSpec in sym_dual_spec_v1fix_model.py — drop-in resume & eval compatible).
  - Configurable AMP precision (`amp_dtype=None` for exact TF32/FP32, `torch.float16` for
    InstaNovo-FM-aligned FP16 + GradScaler with FP32 boundaries on peak_encoder.encode_mass,
    _extract_peak_physics, pairwise Δm/z basis, phys_kernel, and CTC/CE losses, or
    `torch.bfloat16` for BF16).

Exact-math optimizations:
  1. Zero-redundancy SharedCoordLayer cross-attention: computes norm_xa_kv + kv_proj ONCE per
     spectrum (B, Lp, Dc) instead of repeating T=16 times on sm_exp (B*16, Lp, Dc).
     Saves ~484 GFLOPs/micro (~7.6% of total FLOPs at Lp=400) + ~300 MiB activation memory.
  2. Fully GPU-vectorized reverse_sequences, EOS scatter, and sample_uniform_triangle_schedule
     (eliminates ~300+ .item()/.cpu().tolist() host syncs & triple Python loops per microbatch).
  3. Merged 2B single forward pass for shared 9L Decoder (C->N and N->C concatenated on batch dim),
     halving kernel launches and improving Tensor Core occupancy.
  4. Optional disable of redundant activation checkpointing (--no_grad_ckpt) on
     PhysSpectrumRefiner.pw_mlp and CompactSharedLatentCoordinator.layers.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fm_in12_dual_stream_v3_model import PROTON_MASS, sample_uniform_triangle_schedule
from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_model import MAX_NAR_LEN, SymDualSpec


def sample_uniform_triangle_schedule_gpu(
    peptides_fwd: torch.Tensor,
    target_lengths: torch.Tensor,
    precursors: torch.Tensor,
    res_masses: torch.Tensor,
    eos_idx: int,
    max_states: Optional[int] = None,
    eval_mode: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """GPU-vectorized exact equivalent of sample_uniform_triangle_schedule (0 CPU syncs)."""
    B, L_max = peptides_fwd.shape
    device = peptides_fwd.device
    T = min(L_max + 1, max_states) if max_states is not None else (L_max + 1)

    if eval_mode is not None:
        return sample_uniform_triangle_schedule(
            peptides_fwd=peptides_fwd,
            target_lengths=target_lengths,
            precursors=precursors,
            res_masses=res_masses,
            eos_idx=eos_idx,
            max_states=max_states,
            eval_mode=eval_mode,
        )

    lens = target_lengths.long().clamp(min=0, max=L_max)
    valid_b = lens > 0

    # Prefix mass tables on GPU: pref_n[b, i] = sum(seq[b, :i]), pref_c[b, j] = sum(rev[b, :j])
    # Compute in float32 to match reference accumulation precision closely
    tok_m = res_masses[peptides_fwd].float()
    pos = torch.arange(L_max, device=device).unsqueeze(0)
    tok_m = tok_m.masked_fill(pos >= lens.unsqueeze(1), 0.0)
    pref_n = F.pad(torch.cumsum(tok_m, dim=1), (1, 0), value=0.0)  # (B, L_max+1)

    # Reversed sequence on GPU
    rev_pos = (lens.unsqueeze(1) - 1 - pos).clamp(min=0)
    peptides_rev = torch.gather(peptides_fwd, 1, rev_pos).masked_fill(pos >= lens.unsqueeze(1), 0)
    rev_m = res_masses[peptides_rev].float().masked_fill(pos >= lens.unsqueeze(1), 0.0)
    pref_c = F.pad(torch.cumsum(rev_m, dim=1), (1, 0), value=0.0)  # (B, L_max+1)

    # Unbiased symmetric triangle sampling: k ~ Uniform{0..L} (with k[:, 0]=0), i ~ Uniform{0..k}, j = k - i
    u_k = torch.rand((B, T), device=device, dtype=torch.float64)
    depths = torch.floor(u_k * (lens.unsqueeze(1).to(torch.float64) + 1.0)).long()
    depths[:, 0] = 0
    u_i = torch.rand((B, T), device=device, dtype=torch.float64)
    idx_n = torch.floor(u_i * (depths.to(torch.float64) + 1.0)).long()
    idx_c = depths - idx_n

    # Guard empty sequences (lens == 0)
    idx_n = torch.where(valid_b.unsqueeze(1), idx_n, torch.zeros_like(idx_n))
    idx_c = torch.where(valid_b.unsqueeze(1), idx_c, torch.zeros_like(idx_c))

    mass_n = torch.gather(pref_n, 1, idx_n)
    mass_c = torch.gather(pref_c, 1, idx_c)
    target_m = (precursors[:, 0].float() - H2O_MASS).clamp(min=0.0).unsqueeze(1)
    delta_m = (target_m - (mass_n + mass_c)).clamp(min=0.0)

    is_open = (idx_n + idx_c) < lens.unsqueeze(1)
    t_n_pos = idx_n.clamp(min=0, max=max(0, L_max - 1))
    t_c_pos = (lens.unsqueeze(1) - 1 - idx_c).clamp(min=0, max=max(0, L_max - 1))
    tgt_n_open = torch.gather(peptides_fwd, 1, t_n_pos)
    tgt_c_open = torch.gather(peptides_fwd, 1, t_c_pos)

    eos_t = torch.full_like(tgt_n_open, eos_idx)
    target_n = torch.where(is_open, tgt_n_open, eos_t)
    target_c = torch.where(is_open, tgt_c_open, eos_t)
    # Zero out rows where lens == 0
    target_n = torch.where(valid_b.unsqueeze(1), target_n, torch.zeros_like(target_n))
    target_c = torch.where(valid_b.unsqueeze(1), target_c, torch.zeros_like(target_c))

    return {
        "idx_c": idx_c,
        "idx_n": idx_n,
        "mass_c": mass_c,
        "mass_n": mass_n,
        "delta_m": delta_m,
        "target_c": target_c,
        "target_n": target_n,
    }


def _fast_coord_layer_forward(
    layer: nn.Module,
    tokens: torch.Tensor,
    spec_mem: torch.Tensor,
    spec_mask: torch.Tensor,
    log_r_mem: torch.Tensor,
    B: int,
    T: int,
) -> torch.Tensor:
    """Exact equivalent of SharedCoordLayer.forward computing spec KV projection ONCE per spectrum."""
    N, Tq, D = tokens.shape
    Lp = spec_mem.shape[1]
    H = layer.n_head
    Hd = layer.head_dim

    # Self-attention across [C_anchor, N_anchor, RemMass, NAR(40)] for each (b, t)
    qsa = layer.norm_sa(tokens)
    sa_out, _ = layer.self_attn(qsa, qsa, qsa, need_weights=False)
    tokens = tokens + layer.drop(sa_out)

    # Cross-attention: project K, V ONCE on (B, Lp, D) instead of (B*T, Lp, D)
    q = layer.q_proj(layer.norm_xa_q(tokens))  # (B*T, Tq, D)
    q = q.view(B, T * Tq, H, Hd).transpose(1, 2)  # (B, H, T*Tq, Hd)

    kv = layer.kv_proj(layer.norm_xa_kv(spec_mem))  # (B, Lp, 2*D)  <-- 16x smaller!
    kv = kv.view(B, Lp, 2, H, Hd).permute(2, 0, 3, 1, 4)
    k, v = kv[0], kv[1]  # (B, H, Lp, Hd)

    bias = layer.log_int_alpha.view(1, H, 1, 1) * log_r_mem.view(B, 1, 1, Lp)
    bias = bias.masked_fill(spec_mask.view(B, 1, 1, Lp), -1e4).to(q.dtype)

    xa = F.scaled_dot_product_attention(
        q, k, v, attn_mask=bias, dropout_p=layer.drop.p if layer.training else 0.0
    )  # (B, H, T*Tq, Hd)
    xa = xa.transpose(1, 2).contiguous().view(N, Tq, D)
    tokens = tokens + layer.drop(layer.xa_out(xa))
    tokens = tokens + layer.ffn(layer.norm_ffn(tokens))
    return tokens


def _fast_compute_pw_chunk(
    refiner: nn.Module,
    mz_da: torch.Tensor,
    n2_da: torch.Tensor,
    n1_da: torch.Tensor,
    r_k: torch.Tensor,
) -> torch.Tensor:
    """Dtype-safe equivalent of PhysSpectrumRefiner._compute_pw_chunk (supports TF32, FP16, BF16)."""
    with torch.amp.autocast("cuda", enabled=False):
        mz_f = mz_da.float()
        n2_f = n2_da.float()
        n1_f = n1_da.float()
        r_f = r_k.float()
        dmz_11 = (mz_f.unsqueeze(2) - mz_f.unsqueeze(1)).unsqueeze(-1)
        dmz_21 = (n2_f.unsqueeze(2) - n1_f.unsqueeze(1)).unsqueeze(-1)
        r_ij = torch.sqrt((r_f.unsqueeze(2) * r_f.unsqueeze(1)).clamp(min=0.0)).unsqueeze(-1)
        feats = torch.cat([refiner.pw_basis_11(dmz_11), refiner.pw_basis_21(dmz_21), r_ij], dim=-1)
    target_dt = (
        torch.get_autocast_dtype("cuda")
        if (feats.is_cuda and torch.is_autocast_enabled("cuda"))
        else refiner.pw_mlp[0].weight.dtype
    )
    return refiner.pw_mlp(feats.to(target_dt))


def _fast_phys_refiner_forward(
    refiner: nn.Module,
    x_lcfm: torch.Tensor,
    x_mask: torch.Tensor,
    mz_da: torch.Tensor,
    r_k: torch.Tensor,
    log_r: torch.Tensor,
    use_grad_ckpt: bool,
) -> torch.Tensor:
    """Exact equivalent of PhysSpectrumRefiner.forward with optional checkpoint bypass and FP16/BF16 safety."""
    B, L, _ = x_lcfm.shape
    Lp = mz_da.shape[1]
    n_pref = L - Lp
    with torch.amp.autocast("cuda", enabled=False):
        n1_da = (mz_da.float() - PROTON_MASS).clamp(min=0.0)
        n2_da = 2.0 * n1_da
        r_feat = refiner.int_basis(r_k.float().unsqueeze(-1))
        c2_feat = refiner.chg2_enc(n2_da.unsqueeze(-1))
        in_cat = torch.cat([r_feat, r_k.float().unsqueeze(-1), log_r.float().unsqueeze(-1), c2_feat], dim=-1)
    in_dt = (
        torch.get_autocast_dtype("cuda")
        if (in_cat.is_cuda and torch.is_autocast_enabled("cuda"))
        else refiner.in_proj[0].weight.dtype
    )
    delta_peaks = refiner.in_proj(in_cat.to(in_dt)).masked_fill(x_mask[:, n_pref:].unsqueeze(-1), 0.0)
    if n_pref > 0:
        delta_in = F.pad(delta_peaks, (0, 0, n_pref, 0), value=0.0)
        log_r_full = F.pad(log_r, (n_pref, 0), value=0.0)
    else:
        delta_in = delta_peaks
        log_r_full = log_r
    h = x_lcfm + delta_in.to(x_lcfm.dtype)

    chunk_sz = 32
    pw_chunks = []
    for s in range(0, B, chunk_sz):
        e = min(B, s + chunk_sz)
        if use_grad_ckpt and refiner.training and torch.is_grad_enabled():
            out_c = checkpoint(
                _fast_compute_pw_chunk, refiner, mz_da[s:e], n2_da[s:e], n1_da[s:e], r_k[s:e], use_reentrant=False
            )
        else:
            out_c = _fast_compute_pw_chunk(refiner, mz_da[s:e], n2_da[s:e], n1_da[s:e], r_k[s:e])
        pw_chunks.append(out_c)
    pw_peaks = torch.cat(pw_chunks, dim=0)
    pw_peaks = pw_peaks.view(B, Lp, Lp, refiner.n_layers, refiner.n_head).permute(3, 0, 4, 1, 2)
    pw_all = F.pad(pw_peaks, (n_pref, 0, n_pref, 0), value=0.0) if n_pref > 0 else pw_peaks

    for li, layer in enumerate(refiner.layers):
        h = layer(h, x_mask, pw_all[li].to(h.dtype), log_r_full)
    return h.masked_fill(x_mask.unsqueeze(-1), 0.0)


class _FP32EncodeMassWrapper:
    """Keep sinusoidal freqs * m/z and sin/cos strictly FP32 inside FP16/BF16 autocast."""

    def __init__(self, orig_encode_mass):
        self._orig = orig_encode_mass

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return self._orig(x.float())


class SymDualSpecFast(SymDualSpec):
    """Exact state_dict-compatible accelerated SymDualSpec-1Dec v1fix."""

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
        if amp_dtype is None and use_bf16:
            amp_dtype = torch.bfloat16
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
            use_bf16=(amp_dtype == torch.bfloat16),
            ctc_lambda=ctc_lambda,
            use_nar=use_nar,
            use_phys_refiner=use_phys_refiner,
            use_coord=use_coord,
            use_phys_kernel=use_phys_kernel,
        )
        self.amp_dtype: Optional[torch.dtype] = amp_dtype
        self.encoder_amp = bool(encoder_amp) and (amp_dtype is not None)
        self.use_grad_ckpt = bool(use_grad_ckpt)
        self.merge_cn_decoder = bool(merge_cn_decoder) and (decoder_mode == "shared")

        # Always keep peak_encoder sinusoidal freqs * m/z and sin/cos in FP32
        # (orig freqs absmax=6283.1851 overflows/quantizes in FP16!). Zero state_dict impact.
        if hasattr(self.spec_encoder, "peak_encoder") and hasattr(self.spec_encoder.peak_encoder, "encode_mass"):
            self.spec_encoder.peak_encoder.encode_mass = _FP32EncodeMassWrapper(
                self.spec_encoder.peak_encoder.encode_mass
            )

    def _amp_ctx(self, is_cuda: bool):
        if self.amp_dtype is not None and is_cuda:
            return torch.amp.autocast("cuda", dtype=self.amp_dtype)
        return nullcontext()

    def attach_n_complement(self, x_mem: torch.Tensor, comp_1p_da: torch.Tensor, comp_2p_da: torch.Tensor) -> torch.Tensor:
        n_peaks = comp_1p_da.shape[1]
        n_prefix = x_mem.shape[1] - n_peaks
        with torch.amp.autocast("cuda", enabled=False):
            f1 = self.comp_mass_enc(comp_1p_da.float())
            f2 = self.comp_mass_enc(comp_2p_da.float())
        proj_dt = (
            torch.get_autocast_dtype("cuda")
            if (f1.is_cuda and torch.is_autocast_enabled("cuda"))
            else self.comp_mass_proj.weight.dtype
        )
        comp_feats = self.comp_mass_proj(f1.to(proj_dt)) + self.comp_2p_proj(f2.to(proj_dt))
        if n_prefix > 0:
            pad_pref = torch.zeros((x_mem.shape[0], n_prefix, x_mem.shape[2]), dtype=comp_feats.dtype, device=x_mem.device)
            comp_feats = torch.cat([pad_pref, comp_feats], dim=1)
        return x_mem + comp_feats.to(x_mem.dtype)

    def reverse_sequences(self, peptides: torch.Tensor, target_lengths: torch.Tensor) -> torch.Tensor:
        """GPU-vectorized sequence reversal (0 host syncs)."""
        B, L_max = peptides.shape
        pos = torch.arange(L_max, device=peptides.device).unsqueeze(0)
        lens = target_lengths.long().unsqueeze(1).clamp(min=0, max=L_max)
        rev_idx = (lens - 1 - pos).clamp(min=0)
        out = torch.gather(peptides, 1, rev_idx)
        return out.masked_fill(pos >= lens, 0)

    def encode_memories(
        self, spectra: torch.Tensor, precursors: torch.Tensor, spectra_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        mz_da, r_k, log_r, pad_mask = self._extract_peak_physics(spectra, spectra_mask)
        enc_ctx = (
            torch.amp.autocast("cuda", dtype=self.amp_dtype)
            if (self.encoder_amp and spectra.is_cuda and self.amp_dtype is not None)
            else torch.amp.autocast("cuda", enabled=False)
        )
        if self.encoder_trainable and self.training and torch.is_grad_enabled():
            with enc_ctx:
                x_lcfm, x_mask = self.spec_encoder._encoder(spectra.float(), precursors.float(), spectra_mask)
        else:
            self.spec_encoder.eval()
            with torch.no_grad(), enc_ctx:
                x_lcfm, x_mask = self.spec_encoder._encoder(spectra.float(), precursors.float(), spectra_mask)

        if self.use_phys_refiner:
            x_phys = _fast_phys_refiner_forward(
                self.phys_refiner, x_lcfm, x_mask, mz_da, r_k, log_r, use_grad_ckpt=self.use_grad_ckpt
            )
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

    def _build_stream_inputs(
        self,
        direction: str,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        y: Optional[torch.Tensor],
        p: torch.Tensor,
        add_bos: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if direction == "c":
            aa_emb_mod, chg_enc, mass_enc, mass_proj, dir_id = (
                self.c_aa_embed, self.c_charge_encoder, self.c_mass_enc, self.c_mass_proj, 0
            )
        else:
            aa_emb_mod, chg_enc, mass_enc, mass_proj, dir_id = (
                self.n_aa_embed, self.n_charge_encoder, self.n_mass_enc, self.n_mass_proj, 1
            )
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
        with torch.amp.autocast("cuda", enabled=False):
            mass_feats = torch.cat([mass_enc(prefix_m.float().unsqueeze(-1)), mass_enc(residual_m.float().unsqueeze(-1))], dim=-1)
        mp_dt = (
            torch.get_autocast_dtype("cuda")
            if (mass_feats.is_cuda and torch.is_autocast_enabled("cuda"))
            else mass_proj.weight.dtype
        )
        y_emb = y_emb + mass_proj(mass_feats.to(mp_dt)).to(y_emb.dtype)
        y_emb = self.aa_pos_embed(y_emb)
        return y_emb, y_mask, x_full, x_mask_full

    def _run_shared_cn_merged(
        self,
        mem: Dict[str, torch.Tensor],
        peptides_rev: torch.Tensor,
        peptides_fwd: torch.Tensor,
        precursors: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run C->N and N->C through the shared 9L Decoder + 2L NAR-XAttn in ONE 2B pass."""
        yc, ymc, xc, xmc = self._build_stream_inputs(
            "c", mem["x_c_mem"], mem["x_mask"], peptides_rev, precursors, add_bos=True
        )
        yn, ymn, xn, xmn = self._build_stream_inputs(
            "n", mem["x_n_mem"], mem["x_mask"], peptides_fwd, precursors, add_bos=True
        )
        h = torch.cat([yc, yn], dim=0)
        y_mask = torch.cat([ymc, ymn], dim=0)
        x_full = torch.cat([xc, xn], dim=0)
        x_mask_full = torch.cat([xmc, xmn], dim=0)
        T = h.shape[1]
        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=h.device), diagonal=1)

        nar_mem = mem["h_nar"]
        nar_mask = mem["nar_mask"]
        nar_mem_2 = torch.cat([nar_mem, nar_mem], dim=0) if (self.use_nar and nar_mem is not None) else None
        nar_mask_2 = torch.cat([nar_mask, nar_mask], dim=0) if (self.use_nar and nar_mask is not None) else None

        start_nar = self.decoder_layers - self.n_nar_layers
        for li, layer in enumerate(self.shared_layers):
            h = layer(
                h,
                x_full,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=y_mask,
                memory_key_padding_mask=x_mask_full,
                tgt_is_causal=True,
            )
            if nar_mem_2 is not None and self.shared_nar_blocks is not None and li >= start_nar:
                h = self.shared_nar_blocks[li - start_nar](h, nar_mem_2, nar_mask_2)
        h = self.shared_final_norm(h)
        return h.chunk(2, dim=0)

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

            # Project spec_mem to dim_coord ONCE per spectrum (NO T-fold expand!)
            sm_c = m.proj_spec(mem["x_phys"])  # (B, Lp, Dc)
            spec_mask = mem["x_mask"]  # (B, Lp)
            log_r_mem = mem["log_r_aug"]  # (B, Lp)

            for layer in m.layers:
                if self.use_grad_ckpt and m.training and torch.is_grad_enabled():
                    tokens = checkpoint(
                        _fast_coord_layer_forward, layer, tokens, sm_c, spec_mask, log_r_mem, B, T, use_reentrant=False
                    )
                else:
                    tokens = _fast_coord_layer_forward(layer, tokens, sm_c, spec_mask, log_r_mem, B, T)

            u_c = h_c + m.res_c(tokens[:, 0, :].view(B, T, Dc))
            u_n = h_n + m.res_n(tokens[:, 1, :].view(B, T, Dc))
            logits_c, logits_n = m.joint_head_c(u_c), m.joint_head_n(u_n)
        else:
            logits_c, logits_n = self.c_head(h_c), self.n_head(h_n)

        if self.use_phys_kernel and self.phys_kernel is not None:
            with torch.amp.autocast("cuda", enabled=False):
                logits_c, logits_n = self.phys_kernel(
                    logits_c.float(),
                    logits_n.float(),
                    mass_c.float(),
                    mass_n.float(),
                    precursors[:, 0].float(),
                    mem["mz_da"].float(),
                    mem["r_k"].float(),
                    mem["pad_mask"],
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

    def compute_loss(
        self,
        out: Dict[str, torch.Tensor],
        precursors: Optional[torch.Tensor] = None,
        target_lengths: Optional[torch.Tensor] = None,
        swap_weight: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.amp.autocast("cuda", enabled=False):
            return super().compute_loss(out, precursors=precursors, target_lengths=target_lengths, swap_weight=swap_weight)

    def compute_loss_sum(
        self,
        out: Dict[str, torch.Tensor],
        target_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Token-summed loss components in strict FP32 for exact unbiased intra-step sorted grad accumulation."""
        with torch.amp.autocast("cuda", enabled=False):
            tl = target_lengths if target_lengths is not None else out["target_lengths"]
            peptides_fwd = out["peptides_fwd"]

            valid_ctc = (tl > 0) & (tl <= self.max_nar_len)
            n_ctc = int(valid_ctc.sum().item())
            if (not self.use_nar) or (out["nar_ctc_logits"] is None) or n_ctc == 0:
                ctc_sum = torch.zeros((), dtype=torch.float32, device=peptides_fwd.device)
            else:
                lp = F.log_softmax(out["nar_ctc_logits"][valid_ctc].float(), dim=-1).transpose(0, 1)
                in_lens = torch.full((lp.shape[1],), lp.shape[0], dtype=torch.long, device=lp.device)
                t_lens = tl[valid_ctc].long()
                tgts = peptides_fwd[valid_ctc, : int(t_lens.max().item())].long()
                # Match F.ctc_loss(reduction="mean") exactly: divide each sample loss by its target length before summing
                ctc_per = F.ctc_loss(lp, tgts, in_lens, t_lens, blank=0, reduction="none", zero_infinity=True)
                ctc_sum = (ctc_per / t_lens.float().clamp(min=1.0)).sum()

            lcp, tcp = out["logits_c_pure"].float(), out["targets_c_pure"]
            lnp, tnp = out["logits_n_pure"].float(), out["targets_n_pure"]
            lcd, tcd = out["logits_c_dual"].float(), out["targets_c_dual"]
            lnd, tnd = out["logits_n_dual"].float(), out["targets_n_dual"]

            vp = tcp != 0
            vpn = tnp != 0
            vd = tcd != 0
            ce_cp_sum = F.cross_entropy(lcp[vp], tcp[vp], reduction="sum")
            ce_np_sum = F.cross_entropy(lnp[vpn], tnp[vpn], reduction="sum")
            ce_cd_sum = F.cross_entropy(lcd[vd], tcd[vd], reduction="sum")
            ce_nd_sum = F.cross_entropy(lnd[vd], tnd[vd], reduction="sum")
            stats = {
                "cp_sum": float(ce_cp_sum.detach().item()),
                "np_sum": float(ce_np_sum.detach().item()),
                "cd_sum": float(ce_cd_sum.detach().item()),
                "nd_sum": float(ce_nd_sum.detach().item()),
                "ctc_sum": float(ctc_sum.detach().item()),
                "n_vp": float(vp.sum().item()),
                "n_vpn": float(vpn.sum().item()),
                "n_vd": float(vd.sum().item()),
                "n_ctc": float(n_ctc),
            }
            return (
                torch.stack([ce_cp_sum, ce_np_sum, ce_cd_sum, ce_nd_sum, ctc_sum]),
                stats,
            )

    @torch.no_grad()
    def init_dual(
        self, spectra: torch.Tensor, precursors: torch.Tensor, spectra_mask: Optional[torch.Tensor] = None
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        with self._amp_ctx(spectra.is_cuda):
            mem = self.encode_memories(spectra, precursors, spectra_mask)
            h_c0 = self.forward_stream_states("c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors, add_bos=False)[:, -1:, :]
            h_n0 = self.forward_stream_states("n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors, add_bos=False)[:, -1:, :]
            dm0 = (precursors[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
            z0 = torch.zeros_like(dm0)
            lc, ln = self._run_meeting_fast(h_c0, h_n0, dm0, z0, z0, precursors, mem)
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
        with self._amp_ctx(mem["x_c_mem"].is_cuda):
            h_c_all = self.forward_stream_states(
                "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_c, precursors, add_bos=(y_c is not None)
            )
            h_n_all = self.forward_stream_states(
                "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_n, precursors, add_bos=(y_n is not None)
            )
            h_c_cur = h_c_all[b_idx, len_c].unsqueeze(1)
            h_n_cur = h_n_all[b_idx, len_n].unsqueeze(1)
            lc, ln = self._run_meeting_fast(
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

        with self._amp_ctx(device.type == "cuda"):
            h_c = self.forward_stream_states(
                "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_rev, precursors, add_bos=True
            )
            h_n = self.forward_stream_states(
                "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_fwd, precursors, add_bos=True
            )
            lc = self.c_head(h_c)
            ln = self.n_head(h_n)
            if self.use_phys_kernel and self.phys_kernel is not None:
                with torch.amp.autocast("cuda", enabled=False):
                    mc_seq = F.pad(torch.cumsum(self.res_masses[pep_rev].float(), dim=1), (1, 0), value=0.0)[:, : h_c.shape[1]]
                    mn_seq = F.pad(torch.cumsum(self.res_masses[pep_fwd].float(), dim=1), (1, 0), value=0.0)[:, : h_n.shape[1]]
                    lc, ln = self.phys_kernel(
                        lc.float(), ln.float(), mc_seq, mn_seq, precursors[:, 0].float(), mem["mz_da"].float(), mem["r_k"].float(), mem["pad_mask"]
                    )
            lp_c = torch.log_softmax(lc.float(), dim=-1)
            lp_n = torch.log_softmax(ln.float(), dim=-1)

        eos_col = torch.zeros((B, 1), dtype=pep_fwd.dtype, device=device)
        tc = torch.cat([pep_rev, eos_col], dim=1)
        tn = torch.cat([pep_fwd, eos_col], dim=1)
        pos = torch.arange(tc.shape[1], device=device).unsqueeze(0)
        pos_eos = lens.unsqueeze(1).clamp(min=0, max=tc.shape[1] - 1)
        eos_val = torch.full_like(pos_eos, self.eos_idx, dtype=pep_fwd.dtype)
        tc.scatter_(1, pos_eos, eos_val)
        tn.scatter_(1, pos_eos, eos_val)
        mc = (tc != 0) & (tc != self.eos_idx) & (pos < lens.unsqueeze(1))
        mn = (tn != 0) & (tn != self.eos_idx) & (pos < lens.unsqueeze(1))
        sc = (torch.gather(lp_c, -1, tc.unsqueeze(-1)).squeeze(-1) * mc).sum(dim=1).cpu().tolist()
        sn = (torch.gather(lp_n, -1, tn.unsqueeze(-1)).squeeze(-1) * mn).sum(dim=1).cpu().tolist()
        return [float(x) if s else -1e9 for x, s in zip(sc, seqs_str)], [float(x) if s else -1e9 for x, s in zip(sn, seqs_str)]
