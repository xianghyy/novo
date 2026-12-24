"""Gate-Free Dual-Stream v3: Physical Spectrum Refiner + Shared NAR Latent Coordination + Continuous Spectral Kernel."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fm_in12_dual_stream_v2_model import (
    JointMeetingModule,
    StreamDecoder,
    UngatedNARXAttnBlock,
)
from fm_in12_esm35m_model import FourierMassEncoder
from fm_in12_nar_latent_model import MAX_NAR_LEN, FMIn12NARLatent
from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet

PROTON_MASS = 1.00727646688
ABLATION_MODES = ("phys_encoder_only", "shared_nar_coord", "phys_kernel_head")


class MultiScaleScalarBasis(nn.Module):
    """Parameter-free continuous multi-scale Fourier basis on scalar inputs in [0, 1] or Daltons."""

    def __init__(self, num_freqs: int = 32, min_period: float = 0.01, max_period: float = 2.0) -> None:
        super().__init__()
        periods = torch.logspace(math.log10(min_period), math.log10(max_period), num_freqs)
        self.register_buffer("freqs", 2.0 * math.pi / periods, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., 1) -> (..., 2 * num_freqs)
        ang = x.float() * self.freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class PhysPairwiseRefinerLayer(nn.Module):
    """Gate-free Pre-LN Transformer layer with pairwise Δm/z + joint intensity bias and log-intensity key prior."""

    def __init__(self, dim_model: int = 768, n_head: int = 12, dim_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.dim_model = dim_model
        self.n_head = n_head
        self.head_dim = dim_model // n_head
        self.norm1 = nn.LayerNorm(dim_model)
        self.qkv = nn.Linear(dim_model, dim_model * 3)
        self.out_proj = nn.Linear(dim_model, dim_model)
        self.drop = nn.Dropout(dropout)
        # Per-head log-intensity prior temperature alpha_h (initialized at 0.0 -> step 0 preserves LCFM)
        self.log_int_alpha = nn.Parameter(torch.zeros(n_head))

        self.norm2 = nn.LayerNorm(dim_model)
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, dim_model),
            nn.Dropout(dropout),
        )
        nn.init.normal_(self.out_proj.weight, std=1e-3)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.normal_(self.ffn[3].weight, std=1e-3)
        nn.init.zeros_(self.ffn[3].bias)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        pw_bias: torch.Tensor,
        log_r: torch.Tensor,
    ) -> torch.Tensor:
        # x: (B, L, D), pad_mask: (B, L) True=pad, pw_bias: (B, H, L, L), log_r: (B, L)
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, Hd)

        # Attention bias: pairwise Δm/z + joint intensity + per-head log-intensity prior
        int_bias = self.log_int_alpha.view(1, self.n_head, 1, 1) * log_r.view(B, 1, 1, L)
        attn_bias = pw_bias + int_bias.to(pw_bias.dtype)
        attn_bias = attn_bias.masked_fill(pad_mask.view(B, 1, 1, L), -1e4)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.drop.p if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class PhysSpectrumRefiner(nn.Module):
    """Gate-free physical refinement over frozen 180M LCFM peak embeddings.

    Injects:
      1) Scale-invariant root relative intensity r_k = sqrt(I_k / max(I)) + log(r_k)
      2) 2+ charge neutral-mass coordinates 2 * (mz - H+)
      3) Intensity-aware pairwise Δm/z (1+–1+ ladder & isotope spacing, plus 2+–1+ ladder)
    """

    def __init__(
        self,
        dim_model: int = 768,
        n_head: int = 12,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_head = n_head
        self.n_layers = n_layers

        self.int_basis = MultiScaleScalarBasis(num_freqs=32, min_period=0.01, max_period=2.0)
        self.chg2_enc = FourierMassEncoder(dim_model=128)
        in_dim = 64 + 2 + 128  # int_basis(64) + [r_k, log_r](2) + neutral_2p(128)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, dim_model // 2),
            nn.GELU(),
            nn.Linear(dim_model // 2, dim_model),
        )
        nn.init.zeros_(self.in_proj[-1].weight)
        nn.init.zeros_(self.in_proj[-1].bias)

        # Pairwise Δm/z encodings: fine & coarse scales for 1+–1+ (isotopes + residues) and 2+–1+
        self.pw_basis_11 = MultiScaleScalarBasis(num_freqs=24, min_period=0.02, max_period=2500.0)
        self.pw_basis_21 = MultiScaleScalarBasis(num_freqs=12, min_period=0.05, max_period=2500.0)
        pw_in_dim = 48 + 24 + 1  # pw_11(48) + pw_21(24) + sqrt(r_i * r_j)(1)
        self.pw_mlp = nn.Sequential(
            nn.Linear(pw_in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, n_layers * n_head),
        )
        nn.init.normal_(self.pw_mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.pw_mlp[-1].bias)

        self.layers = nn.ModuleList(
            [PhysPairwiseRefinerLayer(dim_model=dim_model, n_head=n_head, dim_ff=2048, dropout=dropout) for _ in range(n_layers)]
        )

    def _compute_pw_chunk(
        self, mz_da: torch.Tensor, n2_da: torch.Tensor, n1_da: torch.Tensor, r_k: torch.Tensor
    ) -> torch.Tensor:
        dmz_11 = (mz_da.unsqueeze(2) - mz_da.unsqueeze(1)).unsqueeze(-1)  # (C, L, L, 1)
        dmz_21 = (n2_da.unsqueeze(2) - n1_da.unsqueeze(1)).unsqueeze(-1)  # (C, L, L, 1)
        r_ij = torch.sqrt((r_k.unsqueeze(2) * r_k.unsqueeze(1)).clamp(min=0.0)).unsqueeze(-1)
        feats = torch.cat([self.pw_basis_11(dmz_11), self.pw_basis_21(dmz_21), r_ij.float()], dim=-1)
        target_dt = torch.bfloat16 if torch.is_autocast_enabled() else self.pw_mlp[0].weight.dtype
        return self.pw_mlp(feats.to(target_dt))  # (C, L, L, n_layers * n_head)

    def forward(
        self,
        x_lcfm: torch.Tensor,
        x_mask: torch.Tensor,
        mz_da: torch.Tensor,
        r_k: torch.Tensor,
        log_r: torch.Tensor,
    ) -> torch.Tensor:
        B, L, _ = x_lcfm.shape
        Lp = mz_da.shape[1]
        n_pref = L - Lp
        n1_da = (mz_da - PROTON_MASS).clamp(min=0.0)
        n2_da = 2.0 * n1_da

        # 1. Input root-intensity + 2+ neutral mass residual on peak slots only
        r_feat = self.int_basis(r_k.unsqueeze(-1))
        c2_feat = self.chg2_enc(n2_da.unsqueeze(-1))
        in_cat = torch.cat([r_feat, r_k.unsqueeze(-1), log_r.unsqueeze(-1), c2_feat], dim=-1).to(self.in_proj[0].weight.dtype)
        delta_peaks = self.in_proj(in_cat).masked_fill(x_mask[:, n_pref:].unsqueeze(-1), 0.0)
        if n_pref > 0:
            delta_in = F.pad(delta_peaks, (0, 0, n_pref, 0), value=0.0)
            log_r_full = F.pad(log_r, (n_pref, 0), value=0.0)
        else:
            delta_in = delta_peaks
            log_r_full = log_r
        h = x_lcfm + delta_in.to(x_lcfm.dtype)

        # 2. Chunked pairwise Δm/z + joint intensity bias over peak slots (pad prefix slots with 0 bias)
        chunk_sz = 32
        pw_chunks = []
        for s in range(0, B, chunk_sz):
            e = min(B, s + chunk_sz)
            if self.training and torch.is_grad_enabled():
                out_c = checkpoint(
                    self._compute_pw_chunk, mz_da[s:e], n2_da[s:e], n1_da[s:e], r_k[s:e], use_reentrant=False
                )
            else:
                out_c = self._compute_pw_chunk(mz_da[s:e], n2_da[s:e], n1_da[s:e], r_k[s:e])
            pw_chunks.append(out_c)
        pw_peaks = torch.cat(pw_chunks, dim=0)  # (B, Lp, Lp, n_layers * H)
        pw_peaks = pw_peaks.view(B, Lp, Lp, self.n_layers, self.n_head).permute(3, 0, 4, 1, 2)  # (n_layers, B, H, Lp, Lp)
        if n_pref > 0:
            pw_all = F.pad(pw_peaks, (n_pref, 0, n_pref, 0), value=0.0)
        else:
            pw_all = pw_peaks

        for li, layer in enumerate(self.layers):
            h = layer(h, x_mask, pw_all[li].to(h.dtype), log_r_full)
        return h.masked_fill(x_mask.unsqueeze(-1), 0.0)


class SharedCoordLayer(nn.Module):
    """Gate-free Pre-LN coordination layer over [C_anchor, N_anchor, Δm_token, Z_NAR(40)] + spectrum XAttn."""

    def __init__(self, dim_model: int = 768, n_head: int = 12, dim_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = dim_model // n_head
        self.norm_sa = nn.LayerNorm(dim_model)
        self.self_attn = nn.MultiheadAttention(dim_model, n_head, dropout=dropout, batch_first=True)
        self.norm_xa_q = nn.LayerNorm(dim_model)
        self.norm_xa_kv = nn.LayerNorm(dim_model)
        self.q_proj = nn.Linear(dim_model, dim_model)
        self.kv_proj = nn.Linear(dim_model, dim_model * 2)
        self.xa_out = nn.Linear(dim_model, dim_model)
        self.log_int_alpha = nn.Parameter(torch.zeros(n_head))
        self.drop = nn.Dropout(dropout)

        self.norm_ffn = nn.LayerNorm(dim_model)
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, dim_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        spec_mem: torch.Tensor,
        spec_mask: torch.Tensor,
        log_r_mem: torch.Tensor,
    ) -> torch.Tensor:
        # tokens: (N, 43, D), spec_mem: (N, Lp, D)
        N, Tq, D = tokens.shape
        Lp = spec_mem.shape[1]
        qsa = self.norm_sa(tokens)
        sa_out, _ = self.self_attn(qsa, qsa, qsa, need_weights=False)
        tokens = tokens + self.drop(sa_out)

        q = self.q_proj(self.norm_xa_q(tokens)).view(N, Tq, self.n_head, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_xa_kv(spec_mem)).view(N, Lp, 2, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        bias = self.log_int_alpha.view(1, self.n_head, 1, 1) * log_r_mem.view(N, 1, 1, Lp)
        bias = bias.masked_fill(spec_mask.view(N, 1, 1, Lp), -1e4).to(q.dtype)
        xa = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        xa = xa.transpose(1, 2).contiguous().view(N, Tq, D)
        tokens = tokens + self.drop(self.xa_out(xa))
        tokens = tokens + self.ffn(self.norm_ffn(tokens))
        return tokens


class SharedLatentCoordinator(nn.Module):
    """Deep gate-free shared NAR latent coordination head (N-AR <-> Z_NAR <-> C-AR)."""

    def __init__(self, vocab_size: int, dim_model: int = 768, n_head: int = 12, n_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.rem_mass_enc = FourierMassEncoder(dim_model=128)
        self.rem_proj = nn.Sequential(
            nn.Linear(128, dim_model),
            nn.GELU(),
            nn.Linear(dim_model, dim_model),
        )
        # Role embeddings: 0=C_anchor, 1=N_anchor, 2=RemMass, 3=NAR_slot
        self.role_emb = nn.Embedding(4, dim_model)
        self.layers = nn.ModuleList(
            [SharedCoordLayer(dim_model=dim_model, n_head=n_head, dim_ff=2048, dropout=dropout) for _ in range(n_layers)]
        )
        self.res_c = nn.Linear(dim_model, dim_model)
        self.res_n = nn.Linear(dim_model, dim_model)
        nn.init.normal_(self.res_c.weight, std=1e-3)
        nn.init.zeros_(self.res_c.bias)
        nn.init.normal_(self.res_n.weight, std=1e-3)
        nn.init.zeros_(self.res_n.bias)

        self.joint_head_c = nn.Linear(dim_model, vocab_size)
        self.joint_head_n = nn.Linear(dim_model, vocab_size)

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
        # h_c, h_n: (B, T, D), delta_m: (B, T), h_nar: (B, 40, D), spec_mem: (B, Lp, D)
        B, T, D = h_c.shape
        N = B * T
        K_nar = h_nar.shape[1]

        e_rem = self.rem_proj(self.rem_mass_enc(delta_m.unsqueeze(-1)).to(self.rem_proj[0].weight.dtype)).to(h_c.dtype)
        c_tok = h_c.reshape(N, 1, D) + self.role_emb.weight[0].view(1, 1, D).to(h_c.dtype)
        n_tok = h_n.reshape(N, 1, D) + self.role_emb.weight[1].view(1, 1, D).to(h_c.dtype)
        m_tok = e_rem.reshape(N, 1, D) + self.role_emb.weight[2].view(1, 1, D).to(h_c.dtype)
        nar_tok = (
            h_nar.unsqueeze(1).expand(B, T, K_nar, D).reshape(N, K_nar, D)
            + self.role_emb.weight[3].view(1, 1, D).to(h_c.dtype)
        )
        tokens = torch.cat([c_tok, n_tok, m_tok, nar_tok], dim=1)  # (N, 43, D)

        Lp = spec_mem.shape[1]
        sm_exp = spec_mem.unsqueeze(1).expand(B, T, Lp, D).reshape(N, Lp, D)
        msk_exp = spec_mask.unsqueeze(1).expand(B, T, Lp).reshape(N, Lp)
        lr_exp = log_r_mem.unsqueeze(1).expand(B, T, Lp).reshape(N, Lp)

        for layer in self.layers:
            if self.training and torch.is_grad_enabled():
                tokens = checkpoint(layer, tokens, sm_exp, msk_exp, lr_exp, use_reentrant=False)
            else:
                tokens = layer(tokens, sm_exp, msk_exp, lr_exp)

        u_c = h_c + self.res_c(tokens[:, 0, :].view(B, T, D))
        u_n = h_n + self.res_n(tokens[:, 1, :].view(B, T, D))
        return self.joint_head_c(u_c), self.joint_head_n(u_n)


class ContinuousSpectralKernelHead(nn.Module):
    """Gate-free Bayesian physical fragment ion kernel log-likelihood (1+/2+, direct+complement)."""

    def __init__(self, res_masses: torch.Tensor, vocab_size: int, valid_aa_mask: torch.Tensor) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.register_buffer("res_masses", res_masses.clone(), persistent=False)
        self.register_buffer("valid_aa_mask", valid_aa_mask.clone(), persistent=False)
        # 4 channels for C-stream (y1+, y2+, b1+_comp, b2+_comp) & 4 for N-stream (b1+, b2+, y1+_comp, y2+_comp)
        self.log_sigma_c = nn.Parameter(torch.full((4,), math.log(0.025)))
        self.log_sigma_n = nn.Parameter(torch.full((4,), math.log(0.025)))
        # Initialized at 0.0 -> step 0 starts on baseline logits; no gates
        self.w_c = nn.Parameter(torch.zeros(4))
        self.w_n = nn.Parameter(torch.zeros(4))

    def _score_channels(
        self,
        theo_ions: torch.Tensor,
        mz_da: torch.Tensor,
        r_k: torch.Tensor,
        pad_mask: torch.Tensor,
        log_sigma: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        # theo_ions: (B, T, V, 4), mz_da: (B, Lp), r_k: (B, Lp)
        # Keep float32 precision for tight sub-0.02 Da Gaussian mass differences
        B, T, V, C = theo_ions.shape
        Lp = mz_da.shape[1]
        sigma = torch.exp(log_sigma.clamp(min=math.log(0.005), max=math.log(0.2)))  # (C,)
        r_clean = r_k.float().masked_fill(pad_mask, 0.0).view(B, 1, 1, Lp)
        mz_exp = mz_da.float().view(B, 1, 1, Lp)

        out = torch.zeros((B, T, V), dtype=torch.float32, device=theo_ions.device)
        # Loop over 4 channels to keep peak memory tiny
        for ch in range(C):
            mu = theo_ions[..., ch].unsqueeze(-1)  # (B, T, V, 1)
            diff = mz_exp - mu
            kern = torch.exp(-0.5 * (diff / sigma[ch]).pow(2)) * r_clean
            phi = torch.log(1e-4 + kern.sum(dim=-1))  # (B, T, V)
            # Center across valid AA tokens so EOS/PAD/SOS remain unshifted
            aa_m = self.valid_aa_mask.view(1, 1, V)
            mean_phi = (phi * aa_m).sum(dim=-1, keepdim=True) / self.valid_aa_mask.sum().clamp(min=1.0)
            phi_centered = (phi - mean_phi) * aa_m
            out = out + weights[ch].float() * phi_centered
        return out

    def forward(
        self,
        logits_c: torch.Tensor,
        logits_n: torch.Tensor,
        mass_c: torch.Tensor,
        mass_n: torch.Tensor,
        prec_mass: torch.Tensor,
        mz_da: torch.Tensor,
        r_k: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # mass_c, mass_n: (B, T), prec_mass: (B,)
        B, T, V = logits_c.shape
        rm = self.res_masses.float().view(1, 1, V)
        mc = mass_c.float().unsqueeze(-1) + H2O_MASS + rm
        mn = mass_n.float().unsqueeze(-1) + rm
        mp = prec_mass.float().view(B, 1, 1)

        # C-stream next token: y1+, y2+, comp_b1+, comp_b2+
        y1 = mc + PROTON_MASS
        y2 = 0.5 * (y1 + PROTON_MASS)
        cb1 = (mp - mc).clamp(min=0.0) + PROTON_MASS
        cb2 = 0.5 * (cb1 + PROTON_MASS)
        ions_c = torch.stack([y1, y2, cb1, cb2], dim=-1)

        # N-stream next token: b1+, b2+, comp_y1+, comp_y2+
        b1 = mn + PROTON_MASS
        b2 = 0.5 * (b1 + PROTON_MASS)
        cy1 = (mp - mn).clamp(min=0.0) + PROTON_MASS
        cy2 = 0.5 * (cy1 + PROTON_MASS)
        ions_n = torch.stack([b1, b2, cy1, cy2], dim=-1)

        e_c = self._score_channels(ions_c, mz_da, r_k, pad_mask, self.log_sigma_c, self.w_c)
        e_n = self._score_channels(ions_n, mz_da, r_k, pad_mask, self.log_sigma_n, self.w_n)
        return logits_c + e_c.to(logits_c.dtype), logits_n + e_n.to(logits_n.dtype)


def sample_uniform_triangle_schedule(
    peptides_fwd: torch.Tensor,
    target_lengths: torch.Tensor,
    precursors: torch.Tensor,
    res_masses: torch.Tensor,
    eos_idx: int,
    max_states: Optional[int] = None,
    eval_mode: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """Parameter-free unbiased uniform sampling over the entire valid (i, j) state triangle {i+j <= L}."""
    B, L_max = peptides_fwd.shape
    device = peptides_fwd.device
    T = min(L_max + 1, max_states) if max_states is not None else (L_max + 1)

    idx_c = torch.zeros((B, T), dtype=torch.long, device=device)
    idx_n = torch.zeros((B, T), dtype=torch.long, device=device)
    mass_c = torch.zeros((B, T), dtype=torch.float32, device=device)
    mass_n = torch.zeros((B, T), dtype=torch.float32, device=device)
    delta_m = torch.zeros((B, T), dtype=torch.float32, device=device)
    target_c = torch.zeros((B, T), dtype=torch.long, device=device)
    target_n = torch.zeros((B, T), dtype=torch.long, device=device)

    target_m_all = (precursors[:, 0].float() - H2O_MASS).clamp(min=0.0)
    pep_cpu = peptides_fwd.detach().cpu().tolist()
    len_cpu = target_lengths.detach().cpu().tolist()
    mass_table = res_masses.detach().cpu().tolist()
    tm_cpu = target_m_all.detach().cpu().tolist()

    for b in range(B):
        L = int(len_cpu[b])
        if L <= 0:
            continue
        seq = pep_cpu[b][:L]
        tm = float(tm_cpu[b])
        pref_n = [0.0] * (L + 1)
        pref_c = [0.0] * (L + 1)
        for k in range(L):
            pref_n[k + 1] = pref_n[k] + float(mass_table[seq[k]])
            pref_c[k + 1] = pref_c[k] + float(mass_table[seq[L - 1 - k]])

        if eval_mode == "alt":
            i = j = 0
            start_c = b % 2 == 0
            pairs = []
            for t in range(L + 1):
                pairs.append((i, j))
                if t == L:
                    break
                take_c = (t % 2 == 0) if start_c else (t % 2 == 1)
                if take_c:
                    j += 1
                else:
                    i += 1
            if len(pairs) > T:
                idxs = torch.linspace(0, len(pairs) - 1, steps=T).round().long().tolist()
                pairs = [pairs[x] for x in idxs]
        elif eval_mode == "c_only":
            pairs = [(0, t) for t in range(min(T, L + 1))]
        else:
            # Unbiased symmetric triangle sampling: depth k ~ Uniform{0..L}, split i ~ Uniform{0..k}, j = k - i
            depths = torch.randint(0, L + 1, (T,))
            depths[0] = 0  # Always cover step-0 parity cleanly
            pairs = []
            for k in depths.tolist():
                i_v = int(torch.randint(0, k + 1, (1,)).item())
                pairs.append((i_v, k - i_v))

        for t, (i_v, j_v) in enumerate(pairs):
            idx_n[b, t] = i_v
            idx_c[b, t] = j_v
            mn = pref_n[i_v]
            mc = pref_c[j_v]
            mass_n[b, t] = mn
            mass_c[b, t] = mc
            delta_m[b, t] = max(0.0, tm - (mn + mc))
            if i_v + j_v < L:
                target_c[b, t] = seq[L - 1 - j_v]
                target_n[b, t] = seq[i_v]
            else:
                target_c[b, t] = eos_idx
                target_n[b, t] = eos_idx

    return {
        "idx_c": idx_c,
        "idx_n": idx_n,
        "mass_c": mass_c,
        "mass_n": mass_n,
        "delta_m": delta_m,
        "target_c": target_c,
        "target_n": target_n,
    }


class FMIn12DualStreamV3(nn.Module):
    """Incremental Gate-Free Dual-Stream v3 supporting controlled ablations."""

    def __init__(
        self,
        residue_set: ResidueSet,
        ablation_mode: str = "phys_encoder_only",
        warmstart_v2_ckpt: Optional[str] = None,
        nar_latent_ckpt: Optional[str] = None,
        dim_model: int = 768,
        n_head: int = 12,
        dim_feedforward: int = 3072,
        encoder_layers: int = 12,
        decoder_layers: int = 9,
        n_nar_layers: int = 3,
        dropout: float = 0.1,
        max_mz: float = 2500.0,
        min_mz: float = 50.0,
        max_charge: int = 10,
        max_nar_len: int = MAX_NAR_LEN,
    ) -> None:
        super().__init__()
        if ablation_mode not in ABLATION_MODES:
            raise ValueError(f"Unknown ablation_mode={ablation_mode}, expected one of {ABLATION_MODES}")
        self.ablation_mode = ablation_mode
        self._residue_set = residue_set
        self.dim_model = dim_model
        self.max_mz = max_mz
        self.max_nar_len = max_nar_len
        self.vocab_size = len(residue_set)
        self.sos_idx = int(residue_set.SOS_INDEX)
        self.eos_idx = int(residue_set.EOS_INDEX)
        self.pad_idx = int(residue_set.PAD_INDEX)

        # Base loader from FMIn12NARLatent schema (use repo-relative path so multi-server paths resolve cleanly)
        esm_dir = str(Path(__file__).resolve().parents[2] / "MS_Peptide_Foundation/checkpoints/stage1/esm2_t12_35M_UR50D_ptm_ft")
        src = FMIn12NARLatent(
            residue_set=residue_set,
            foundation_checkpoint=None,
            ar_warmstart_ckpt=None,
            nar_ckpt=None,
            esm_ckpt_dir=esm_dir,
            unfreeze_esm_layers=0,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            n_nar_gated_layers=n_nar_layers,
            dropout=dropout,
            max_mz=max_mz,
            min_mz=min_mz,
            max_charge=max_charge,
            max_nar_len=max_nar_len,
        )
        if nar_latent_ckpt and not warmstart_v2_ckpt:
            sd = torch.load(nar_latent_ckpt, map_location="cpu", weights_only=False)
            state = sd["model"] if "model" in sd else sd["state_dict"]
            src.load_state_dict(state, strict=True)

        self.spec_encoder = src.base
        self.aa_pos_embed = copy.deepcopy(src.base.aa_pos_embed)
        for attr in ("decoder", "head", "aa_embed", "charge_encoder", "aa_pos_embed"):
            if hasattr(self.spec_encoder, attr):
                delattr(self.spec_encoder, attr)

        self.spec_pool = src.spec_pool
        self.spec_to_mem = src.spec_to_mem
        self.nar_drafter = src.nar_drafter
        self.nar_proj = src.nar_proj
        self.register_buffer("res_masses", src.res_masses.clone(), persistent=False)

        # Freeze 180M LCFM base spectrum encoder & pooling always
        for mod in (self.spec_encoder, self.spec_pool, self.spec_to_mem):
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()

        # Freeze NAR drafter in v3a; unfreeze top 3 CTC decoder layers + nar_proj in v3b/v3c
        for mod in (self.nar_drafter, self.nar_proj):
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()

        # 1. Pure C-Stream & N-Stream (9 layers each, gate-free)
        self.c_stream = StreamDecoder(
            vocab_size=self.vocab_size,
            sos_idx=self.sos_idx,
            pad_idx=self.pad_idx,
            res_masses=self.res_masses,
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            decoder_layers=decoder_layers,
            n_nar_layers=n_nar_layers,
            dropout=dropout,
            max_charge=max_charge,
        )
        self.n_stream = copy.deepcopy(self.c_stream)
        self.comp_mass_enc = FourierMassEncoder(dim_model=128)
        self.comp_mass_proj = nn.Linear(128, dim_model)
        nn.init.zeros_(self.comp_mass_proj.weight)
        nn.init.zeros_(self.comp_mass_proj.bias)

        # 2+ complement mass projection for N-Stream
        self.comp_2p_proj = nn.Linear(128, dim_model)
        nn.init.zeros_(self.comp_2p_proj.weight)
        nn.init.zeros_(self.comp_2p_proj.bias)

        # 2. Gate-free Physical Spectrum Refiner (root-intensity + Pairwise Δm/z + 2+ ladders)
        self.phys_refiner = PhysSpectrumRefiner(dim_model=dim_model, n_head=n_head, n_layers=2, dropout=dropout)

        # 3. Meeting / Shared NAR Coordination module
        self.use_shared_coord = ablation_mode in ("shared_nar_coord", "phys_kernel_head")
        self.use_phys_kernel = ablation_mode == "phys_kernel_head"

        if self.use_shared_coord:
            # Adapter injecting refined physical spectrum features into NAR decoder memory (zero-init residual)
            self.nar_phys_adapter = nn.Linear(dim_model, dim_model)
            nn.init.zeros_(self.nar_phys_adapter.weight)
            nn.init.zeros_(self.nar_phys_adapter.bias)
            self.meeting = SharedLatentCoordinator(
                vocab_size=self.vocab_size, dim_model=dim_model, n_head=n_head, n_layers=2, dropout=dropout
            )
            # Unfreeze top 3 NAR decoder layers + nar_proj so Z_NAR adapts to bidirectional coordination
            for layer in self.nar_drafter.ctc_decoder.layers[-3:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.nar_proj.parameters():
                p.requires_grad = True
        else:
            self.nar_phys_adapter = None
            self.meeting = JointMeetingModule(vocab_size=self.vocab_size, dim_model=dim_model, dropout=dropout)

        if self.use_phys_kernel:
            valid_aa = torch.zeros((self.vocab_size,), dtype=torch.float32)
            for idx, tok in enumerate(residue_set.vocab):
                if tok not in residue_set.special_tokens and self.res_masses[idx] > 0:
                    valid_aa[idx] = 1.0
            self.phys_kernel = ContinuousSpectralKernelHead(self.res_masses, self.vocab_size, valid_aa)
        else:
            self.phys_kernel = None

        # Learnable homoscedastic uncertainty weights for [cp, np, cd, nd] (zero manual 0.25/0.50 weights)
        self.loss_log_vars = nn.Parameter(torch.zeros(4))

        if warmstart_v2_ckpt:
            self.load_from_v2_or_v3(warmstart_v2_ckpt)
        elif nar_latent_ckpt:
            sd_full = torch.load(nar_latent_ckpt, map_location="cpu", weights_only=False)
            st = sd_full["model"] if "model" in sd_full else sd_full["state_dict"]
            self.c_stream.aa_embed.load_state_dict({k.replace("base.aa_embed.", ""): v for k, v in st.items() if k.startswith("base.aa_embed.")})
            self.c_stream.charge_encoder.load_state_dict({k.replace("base.charge_encoder.", ""): v for k, v in st.items() if k.startswith("base.charge_encoder.")})
            self.c_stream.decoder.load_state_dict({k.replace("base.decoder.", ""): v for k, v in st.items() if k.startswith("base.decoder.")})
            self.c_stream.head.load_state_dict({k.replace("base.head.", ""): v for k, v in st.items() if k.startswith("base.head.")})
            self.c_stream.mass_enc.load_state_dict(src.mass_enc.state_dict())
            self.c_stream.mass_proj.load_state_dict(src.mass_proj.state_dict())
            for idx, blk in enumerate(src.nar_blocks):
                self.c_stream.nar_blocks[idx] = UngatedNARXAttnBlock.from_gated_block(
                    blk, dim_model=dim_model, n_head=n_head, dropout=dropout
                )
            self.n_stream.load_state_dict(self.c_stream.state_dict())
            self.meeting.joint_head_c.load_state_dict(self.c_stream.head.state_dict())
            self.meeting.joint_head_n.load_state_dict(self.n_stream.head.state_dict())

    def load_from_v2_or_v3(self, ckpt_path: str) -> None:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        st = sd["model"] if "model" in sd else sd["state_dict"]
        own = self.state_dict()
        loaded = 0
        for k, v in st.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)
                loaded += 1
        # If warmstarting v3b/v3c from v2 or v3a, copy joint heads cleanly if missing
        if "meeting.joint_head_c.weight" in st and "meeting.joint_head_c.weight" in own:
            own["meeting.joint_head_c.weight"].copy_(st["meeting.joint_head_c.weight"])
            own["meeting.joint_head_c.bias"].copy_(st["meeting.joint_head_c.bias"])
            own["meeting.joint_head_n.weight"].copy_(st["meeting.joint_head_n.weight"])
            own["meeting.joint_head_n.bias"].copy_(st["meeting.joint_head_n.bias"])
        print(f"Warmstarted {loaded}/{len(own)} tensors into DualStreamV3[{self.ablation_mode}] from {ckpt_path}", flush=True)

    @property
    def residue_set(self) -> ResidueSet:
        return self._residue_set

    def get_residue_masses(self, mass_scale: int) -> torch.Tensor:
        return self.spec_encoder.get_residue_masses(mass_scale)

    def get_eos_index(self) -> int:
        return self.eos_idx

    def get_empty_index(self) -> int:
        return self.pad_idx

    def decode(self, sequence: torch.Tensor) -> List[str]:
        return self.spec_encoder.decode(sequence)

    @staticmethod
    def _reverse_valid_tokens(tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, _ = tokens.shape
        out = torch.zeros_like(tokens)
        for b in range(B):
            n = int(lengths[b].item())
            if n > 0:
                out[b, :n] = torch.flip(tokens[b, :n], dims=[0])
        return out

    @staticmethod
    def _make_targets_with_eos(peptides: torch.Tensor, target_lengths: torch.Tensor, eos_idx: int) -> torch.Tensor:
        B, L = peptides.shape
        out = torch.zeros((B, L + 1), dtype=torch.long, device=peptides.device)
        out[:, :L] = peptides
        out[torch.arange(B, device=peptides.device), target_lengths] = eos_idx
        return out

    def _extract_peak_physics(
        self, spectra: torch.Tensor, precursors: torch.Tensor, spectra_mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if spectra_mask is None:
            spectra_mask = spectra.sum(dim=-1) == 0
        mz_da = (spectra[..., 0].float() * self.max_mz).masked_fill(spectra_mask, 0.0)
        raw_i = spectra[..., 1].float().masked_fill(spectra_mask, 0.0)
        max_i = raw_i.amax(dim=1, keepdim=True).clamp(min=1e-6)
        r_k = (raw_i / max_i).clamp(min=0.0, max=1.0).masked_fill(spectra_mask, 0.0)
        log_r = torch.log(r_k.clamp(min=1e-4)).masked_fill(spectra_mask, -9.21034)
        return mz_da, r_k, log_r, spectra_mask

    def encode_memories(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        self.spec_encoder.eval()
        self.spec_pool.eval()
        self.spec_to_mem.eval()
        if not self.use_shared_coord:
            self.nar_drafter.eval()
            self.nar_proj.eval()
        else:
            self.nar_drafter.fm_encoder.eval()
            self.nar_drafter.bridge.eval()

        mz_da, r_k, log_r, pad_mask = self._extract_peak_physics(spectra, precursors, spectra_mask)

        # 1. Frozen 180M LCFM Base Spectrum Encoder + Frozen NAR encoder
        with torch.no_grad():
            x_lcfm, x_mask = self.spec_encoder._encoder(spectra, precursors, spectra_mask)
            z_spec = self.spec_pool(x_lcfm, x_mask)
            sem_tok = self.spec_to_mem(z_spec).unsqueeze(1)
            enc_out, enc_mask = self.nar_drafter.fm_encoder._encoder(spectra, precursors, spectra_mask)
            nar_mem_base = self.nar_drafter.bridge(enc_out)

        # 2. Gate-free Physical Spectrum Refinement (root-intensity + Pairwise Δm/z + 2+ ladders)
        x_phys = self.phys_refiner(x_lcfm, x_mask, mz_da, r_k, log_r)
        x_c_mem = torch.cat([sem_tok, x_phys], dim=1)
        sem_mask = torch.zeros((x_mask.shape[0], 1), dtype=torch.bool, device=x_mask.device)
        x_mask_aug = torch.cat([sem_mask, x_mask], dim=1)
        n_pref_aug = x_c_mem.shape[1] - mz_da.shape[1]
        log_r_aug = F.pad(log_r, (n_pref_aug, 0), value=0.0)

        # 3. NAR Global Structural Latent Canvas Z_NAR
        dec = self.nar_drafter.ctc_decoder
        if self.use_shared_coord:
            nar_mem = nar_mem_base + self.nar_phys_adapter(x_phys).masked_fill(enc_mask.unsqueeze(-1), 0.0)
            masses = dec.mass_encoder(precursors[:, None, [0]].float())
            charge_idx = (precursors[:, 1].long() - 1).clamp(min=0, max=dec.charge_encoder.num_embeddings - 1)
            charges = dec.charge_encoder(charge_idx)
            prec_emb = masses + charges[:, None, :]
            h = dec.pos_encoder(prec_emb.repeat(1, dec.max_pep_len, 1))
            n_layers = len(dec.layers)
            for li, mod in enumerate(dec.layers):
                if li < n_layers - 3:
                    with torch.no_grad():
                        h = mod(h, nar_mem_base, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=enc_mask)
                else:
                    h = mod(h, nar_mem, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=enc_mask)
            h_nar = self.nar_proj(h)
        else:
            with torch.no_grad():
                masses = dec.mass_encoder(precursors[:, None, [0]].float())
                charge_idx = (precursors[:, 1].long() - 1).clamp(min=0, max=dec.charge_encoder.num_embeddings - 1)
                charges = dec.charge_encoder(charge_idx)
                prec_emb = masses + charges[:, None, :]
                h = dec.pos_encoder(prec_emb.repeat(1, dec.max_pep_len, 1))
                for mod in dec.layers:
                    h = mod(h, nar_mem_base, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=enc_mask)
                h_nar = self.nar_proj(h)

        nar_mask = torch.zeros((h_nar.shape[0], h_nar.shape[1]), dtype=torch.bool, device=h_nar.device)

        # 4. N-Stream physical complement features (1+ and 2+ complement neutral coordinates)
        comp_1p_da = (precursors[:, 0:1].float() - mz_da).clamp(min=0.0).unsqueeze(-1)
        n2_da = 2.0 * (mz_da - PROTON_MASS).clamp(min=0.0)
        comp_2p_da = (precursors[:, 0:1].float() - n2_da).clamp(min=0.0).unsqueeze(-1)
        x_n_mem = self.attach_n_complement(x_c_mem, comp_1p_da, comp_2p_da)

        return {
            "x_c_mem": x_c_mem,
            "x_n_mem": x_n_mem,
            "x_mask": x_mask_aug,
            "h_nar": h_nar,
            "nar_mask": nar_mask,
            "mz_da": mz_da,
            "r_k": r_k,
            "pad_mask": pad_mask,
            "log_r_aug": log_r_aug,
        }

    def attach_n_complement(self, x_c_mem: torch.Tensor, comp_1p_da: torch.Tensor, comp_2p_da: torch.Tensor) -> torch.Tensor:
        n_peaks = comp_1p_da.shape[1]
        n_prefix = x_c_mem.shape[1] - n_peaks
        c1 = self.comp_mass_proj(self.comp_mass_enc(comp_1p_da).to(self.comp_mass_proj.weight.dtype))
        c2 = self.comp_2p_proj(self.comp_mass_enc(comp_2p_da).to(self.comp_2p_proj.weight.dtype))
        comp_feats = c1 + c2
        if n_prefix > 0:
            pad_pref = torch.zeros((x_c_mem.shape[0], n_prefix, x_c_mem.shape[2]), dtype=comp_feats.dtype, device=x_c_mem.device)
            comp_feats = torch.cat([pad_pref, comp_feats], dim=1)
        return x_c_mem + comp_feats.to(x_c_mem.dtype)

    def _run_meeting(
        self,
        h_c_t: torch.Tensor,
        h_n_t: torch.Tensor,
        delta_m: torch.Tensor,
        mass_c: torch.Tensor,
        mass_n: torch.Tensor,
        precursors: torch.Tensor,
        mem: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_shared_coord:
            lc, ln = self.meeting(
                h_c_t,
                h_n_t,
                delta_m,
                mem["h_nar"],
                mem["x_c_mem"],
                mem["x_mask"],
                mem["log_r_aug"],
            )
        else:
            lc, ln = self.meeting(h_c_t, h_n_t, delta_m)

        if self.phys_kernel is not None:
            lc, ln = self.phys_kernel(
                lc, ln, mass_c, mass_n, precursors[:, 0], mem["mz_da"], mem["r_k"], mem["pad_mask"]
            )
        return lc, ln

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
        x_c_mem, x_n_mem = mem["x_c_mem"], mem["x_n_mem"]
        x_mask, h_nar, nar_mask = mem["x_mask"], mem["h_nar"], mem["nar_mask"]

        peptides_fwd = self._reverse_valid_tokens(peptides_rev, target_lengths)
        targets_c_pure = self._make_targets_with_eos(peptides_rev, target_lengths, self.eos_idx)
        targets_n_pure = self._make_targets_with_eos(peptides_fwd, target_lengths, self.eos_idx)

        h_c_all = self.c_stream.forward_states(
            x_c_mem, x_mask, h_nar, nar_mask, peptides_rev, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=True
        )
        logits_c_pure = self.c_stream.head(h_c_all)

        h_n_all = self.n_stream.forward_states(
            x_n_mem, x_mask, h_nar, nar_mask, peptides_fwd, precursors, self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=True
        )
        logits_n_pure = self.n_stream.head(h_n_all)

        # In SharedLatentCoordinator mode, sample up to 16 frontier states per sequence across the triangle to stay fast on 3090
        max_states = 16 if (self.use_shared_coord and eval_mode is None) else None
        sched = sample_uniform_triangle_schedule(
            peptides_fwd, target_lengths, precursors, self.res_masses, self.eos_idx, max_states=max_states, eval_mode=eval_mode
        )
        B, T, D = h_c_all.shape[0], sched["idx_c"].shape[1], h_c_all.shape[2]
        h_c_t = torch.gather(h_c_all, 1, sched["idx_c"].unsqueeze(-1).expand(B, T, D))
        h_n_t = torch.gather(h_n_all, 1, sched["idx_n"].unsqueeze(-1).expand(B, T, D))

        logits_c_dual, logits_n_dual = self._run_meeting(
            h_c_t, h_n_t, sched["delta_m"], sched["mass_c"], sched["mass_n"], precursors, mem
        )

        return {
            "logits_c_pure": logits_c_pure,
            "logits_n_pure": logits_n_pure,
            "targets_c_pure": targets_c_pure,
            "targets_n_pure": targets_n_pure,
            "logits_c_dual": logits_c_dual,
            "logits_n_dual": logits_n_dual,
            "targets_c_dual": sched["target_c"],
            "targets_n_dual": sched["target_n"],
        }

    def compute_loss(self, out: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        tcp, tnp = out["targets_c_pure"], out["targets_n_pure"]
        tcd, tnd = out["targets_c_dual"], out["targets_n_dual"]
        vp = tcp != 0
        vd = tcd != 0

        ce_cp = F.cross_entropy(out["logits_c_pure"].float()[vp], tcp[vp])
        ce_np = F.cross_entropy(out["logits_n_pure"].float()[vp], tnp[vp])
        ce_cd = F.cross_entropy(out["logits_c_dual"].float()[vd], tcd[vd])
        ce_nd = F.cross_entropy(out["logits_n_dual"].float()[vd], tnd[vd])

        # Learnable homoscedastic uncertainty loss weighting (zero manual magic weights)
        lv = self.loss_log_vars.clamp(-4.0, 4.0)
        losses = torch.stack([ce_cp, ce_np, ce_cd, ce_nd])
        total = (0.5 * torch.exp(-lv) * losses + 0.5 * lv).sum()
        stats = {
            "cp": float(ce_cp.item()),
            "np": float(ce_np.item()),
            "cd": float(ce_cd.item()),
            "nd": float(ce_nd.item()),
        }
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
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        spectra_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mem = self.encode_memories(spectra, precursors, spectra_mask)
            h_c0 = self.c_stream.forward_states(
                mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors,
                self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=False,
            )[:, -1:, :]
            h_n0 = self.n_stream.forward_states(
                mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors,
                self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=False,
            )[:, -1:, :]
            dm0 = (precursors[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
            z0 = torch.zeros_like(dm0)
            lc, ln = self._run_meeting(h_c0, h_n0, dm0, z0, z0, precursors, mem)
        return (
            mem,
            torch.log_softmax(lc[:, 0, :].float(), dim=-1),
            torch.log_softmax(ln[:, 0, :].float(), dim=-1),
        )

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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_c_all = self.c_stream.forward_states(
                mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_c, precursors,
                self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=(y_c is not None),
            )
            h_n_all = self.n_stream.forward_states(
                mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_n, precursors,
                self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=(y_n is not None),
            )
            h_c_cur = h_c_all[b_idx, len_c].unsqueeze(1)
            h_n_cur = h_n_all[b_idx, len_n].unsqueeze(1)
            lc, ln = self._run_meeting(
                h_c_cur,
                h_n_cur,
                delta_m.float().clamp(min=0.0).unsqueeze(1),
                mass_c.float().unsqueeze(1),
                mass_n.float().unsqueeze(1),
                precursors,
                mem,
            )
        return torch.log_softmax(lc[:, 0, :].float(), dim=-1), torch.log_softmax(ln[:, 0, :].float(), dim=-1)

    @torch.no_grad()
    def score_pure_directions(
        self,
        seqs_str: List[str],
        precursors: torch.Tensor,
        mem: Dict[str, torch.Tensor],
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
        pep_rev = self._reverse_valid_tokens(pep_fwd, lens)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_c = self.c_stream.forward_states(
                mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_rev, precursors,
                self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=True,
            )
            h_n = self.n_stream.forward_states(
                mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], pep_fwd, precursors,
                self.spec_encoder.peak_encoder, self.aa_pos_embed, add_bos=True,
            )
            lc = self.c_stream.head(h_c)
            ln = self.n_stream.head(h_n)
            if self.phys_kernel is not None:
                mc_seq = F.pad(torch.cumsum(self.res_masses[pep_rev], dim=1), (1, 0), value=0.0)[:, : h_c.shape[1]]
                mn_seq = F.pad(torch.cumsum(self.res_masses[pep_fwd], dim=1), (1, 0), value=0.0)[:, : h_n.shape[1]]
                lc, ln = self.phys_kernel(
                    lc, ln, mc_seq, mn_seq, precursors[:, 0], mem["mz_da"], mem["r_k"], mem["pad_mask"]
                )
            lp_c = torch.log_softmax(lc.float(), dim=-1)
            lp_n = torch.log_softmax(ln.float(), dim=-1)

        tc = self._make_targets_with_eos(pep_rev, lens, self.eos_idx)
        tn = self._make_targets_with_eos(pep_fwd, lens, self.eos_idx)
        mc = (tc != 0) & (tc != self.eos_idx)
        mn = (tn != 0) & (tn != self.eos_idx)
        sc = (torch.gather(lp_c, -1, tc.unsqueeze(-1)).squeeze(-1) * mc).sum(dim=1).cpu().tolist()
        sn = (torch.gather(lp_n, -1, tn.unsqueeze(-1)).squeeze(-1) * mn).sum(dim=1).cpu().tolist()
        return [float(x) if s else -1e9 for x, s in zip(sc, seqs_str)], [float(x) if s else -1e9 for x, s in zip(sn, seqs_str)]
