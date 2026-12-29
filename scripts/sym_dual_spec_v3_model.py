"""SymDualSpec-v3: CrossNovo-grade Detached NAR + Open-Step-Only Residual Meeting + Charge Physics.

Strictly fixes the 4 measured root causes diagnosed on SymDualSpec v1fix/v2phys (n_peaks=200, beam=5):

  1. Cross-Decoder Gradient Blocking (CrossNovo):
       - Inside DetachedCTCNARCanvas, .detach() sits strictly BETWEEN final_norm(h) and out_proj(h):
           h_nar = out_proj(h.detach())
       - Exact guarantee:
           * nar_canvas.{in_proj, mass_encoder, charge_encoder, layers, final_norm, ctc_head}
             receive 100% pure CTC loss gradient and EXACTLY 0.0 AR/Coordinator gradient!
             (Fixes v2phys measured ||g_AR|| = 1.99x ||g_CTC||, cos = +0.1446 contamination.)
           * nar_canvas.out_proj receives AR/Coordinator gradient (no dead/frozen projection!).

  2. Full-Width NAR Capacity + Earlier Multi-Layer Cross-Decoder Injection:
       - nar_canvas upgraded from 4L d=512 (ff=1536) to 6L d=768 (ff=2048) matching decoder width.
       - LightNARXAttnBlock expanded from top 2 layers (7..8) to top 6 layers (3..8) so AR reads
         the uncorrupted global bidirectional draft far earlier (incl. step-0 N/C starts).

  3. Non-Trivial Open-Step-Only Supervision for ResidualSharedLatentCoordinator (rem >= 2):
       - Excludes EOS (i+j == L) and rem == 1 (i+j == L-1) from dual/Coordinator training, because
         Knapsack deterministically handles both at inference (EOS is masked to -inf; rem=1 is
         mass-locked). Eliminates the measured v2phys bottleneck where Coordinator spent
         mean|Δlogit|=4.68 on EOS/rem=1 vs only 0.22 on rem>=5 (72% of real decoding steps).
       - Pure heads keep full-sequence (0..L incl. EOS) supervision for intact LM calibration.

  4. Preserves all verified v2phys wins (0 gates, 0 SwapBT, 0 arbitrary magic ratios):
       - ResidualSharedLatentCoordinator (no joint_head_c/n, strict zero-init res_c/res_n)
       - Unified ChargeAwareExpandedSpectralKernelHead (32 scalars, z>=2/z>=3, min_mz=50 Da)
         applied to BOTH pure and dual logits during BOTH training and evaluation.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fm_in12_dual_stream_v3_model import PROTON_MASS
from fm_in12_dual_stream_v5_model import LightNARXAttnBlock
from fm_primenovo_model import PrecursorMassEncoder, SinusoidalPositionalEncoder
from instanovo.constants import H2O_MASS
from instanovo.utils.residues import ResidueSet
from sym_dual_spec_v1fix_model import MAX_NAR_LEN
from sym_dual_spec_v2_phys_model import SymDualSpecV2Phys


class DetachedCTCNARCanvas(nn.Module):
    """Full-width Pre-LN bidirectional NAR canvas with CrossNovo-style gradient blocking.

    Gradient boundary:
        ctc_logits = ctc_head(h)          <-- pure CTC gradient flows into NAR backbone
        h_nar      = out_proj(h.detach()) <-- AR/Coordinator reads detached h, trains out_proj only
    """

    def __init__(
        self,
        vocab_size: int,
        dim_spec: int = 768,
        dim_nar: int = 768,
        n_head: int = 12,
        dim_ff: int = 2048,
        n_layers: int = 6,
        max_nar_len: int = MAX_NAR_LEN,
        max_charge: int = 10,
        dropout: float = 0.1,
        detach_nar_to_ar: bool = True,
    ) -> None:
        super().__init__()
        self.max_nar_len = max_nar_len
        self.dim_nar = dim_nar
        self.n_layers = n_layers
        self.detach_nar_to_ar = bool(detach_nar_to_ar)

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
        h_for_ar = h.detach() if self.detach_nar_to_ar else h
        h_nar = self.out_proj(h_for_ar)
        return h_nar, ctc_logits


def sample_open_dual_schedule(
    peptides_fwd: torch.Tensor,
    target_lengths: torch.Tensor,
    precursors: torch.Tensor,
    res_masses: torch.Tensor,
    eos_idx: int,
    max_states: Optional[int] = 16,
    eval_mode: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """Sample ONLY non-trivial open dual states where rem_L = L - (i + j) >= 2 (no EOS, no rem=1).

    For peptides with L < 2, all positions are padded (target=0) and excluded from dual CE.
    """
    B, L_max = peptides_fwd.shape
    device = peptides_fwd.device
    if L_max < 2:
        T = 1
        z_l = torch.zeros((B, T), dtype=torch.long, device=device)
        z_f = torch.zeros((B, T), dtype=torch.float32, device=device)
        return {"idx_c": z_l, "idx_n": z_l.clone(), "mass_c": z_f, "mass_n": z_f.clone(), "delta_m": z_f.clone(), "target_c": z_l.clone(), "target_n": z_l.clone()}

    # Open depths k in [0, L-2] have L-1 distinct depths
    max_open_t = L_max - 1
    T = min(max_open_t, max_states) if max_states is not None else max_open_t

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
        if L < 2:
            continue
        seq = pep_cpu[b][:L]
        tm = float(tm_cpu[b])
        pref_n = [0.0] * (L + 1)
        pref_c = [0.0] * (L + 1)
        for k in range(L):
            pref_n[k + 1] = pref_n[k] + float(mass_table[seq[k]])
            pref_c[k + 1] = pref_c[k] + float(mass_table[seq[L - 1 - k]])

        max_k = L - 2  # Guarantees rem_L = L - k >= 2 (strictly open, never EOS or rem=1)
        if eval_mode == "alt":
            i = j = 0
            start_c = b % 2 == 0
            pairs = []
            for t in range(max_k + 1):
                pairs.append((i, j))
                if t == max_k:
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
            pairs = [(0, t) for t in range(min(T, max_k + 1))]
        else:
            depths = torch.randint(0, max_k + 1, (T,))
            depths[0] = 0  # Always cover step-0 (i_n=0, j_c=0) parity cleanly
            pairs = []
            for k in depths.tolist():
                i_v = int(torch.randint(0, k + 1, (1,)).item())
                pairs.append((i_v, k - i_v))

        for t, (i_v, j_v) in enumerate(pairs):
            assert i_v + j_v <= L - 2
            idx_n[b, t] = i_v
            idx_c[b, t] = j_v
            mn = pref_n[i_v]
            mc = pref_c[j_v]
            mass_n[b, t] = mn
            mass_c[b, t] = mc
            delta_m[b, t] = max(0.0, tm - (mn + mc))
            target_c[b, t] = seq[L - 1 - j_v]
            target_n[b, t] = seq[i_v]

    return {
        "idx_c": idx_c,
        "idx_n": idx_n,
        "mass_c": mass_c,
        "mass_n": mass_n,
        "delta_m": delta_m,
        "target_c": target_c,
        "target_n": target_n,
    }


class SymDualSpecV3(SymDualSpecV2Phys):
    """CrossNovo-detached full-width NAR + multi-layer guidance + open-step-only Coordinator."""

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
        ctc_lambda: float = 0.1,
        use_nar: bool = True,
        use_phys_refiner: bool = True,
        use_coord: bool = True,
        use_phys_kernel: bool = True,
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
            ctc_lambda=ctc_lambda,
            use_nar=use_nar,
            use_phys_refiner=use_phys_refiner,
            use_coord=use_coord,
            use_phys_kernel=use_phys_kernel,
        )
        self.detach_nar_to_ar = bool(detach_nar_to_ar)
        self.open_dual_only = bool(open_dual_only)
        self.nar_canvas_layers = int(nar_canvas_layers)
        self.nar_dim = int(nar_dim)
        self.nar_n_head = int(nar_n_head)
        self.nar_dim_ff = int(nar_dim_ff)

        # Replace 4L d=512 non-detached NAR canvas with full-width CrossNovo-detached NAR canvas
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
            # Rebuild NAR cross-attention blocks for n_nar_layers (e.g., layers 3..8 = 6 blocks)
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
        eos_col = torch.zeros((B, 1), dtype=peptides_rev.dtype, device=peptides_rev.device)

        h_c_all = self.forward_stream_states(
            "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], peptides_rev, precursors, add_bos=True
        )
        h_n_all = self.forward_stream_states(
            "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], peptides_fwd, precursors, add_bos=True
        )

        # Unified charge-aware physics kernel on BOTH pure and dual logits
        logits_c_pure = self.c_head(h_c_all)
        logits_n_pure = self.n_head(h_n_all)
        mc_seq = F.pad(torch.cumsum(self.res_masses[peptides_rev], dim=1), (1, 0), value=0.0)[:, : h_c_all.shape[1]]
        mn_seq = F.pad(torch.cumsum(self.res_masses[peptides_fwd], dim=1), (1, 0), value=0.0)[:, : h_n_all.shape[1]]
        logits_c_pure, logits_n_pure = self._apply_phys_kernel(
            logits_c_pure, logits_n_pure, mc_seq, mn_seq, precursors, mem
        )

        # Pure heads keep full-sequence supervision (0..L incl. EOS)
        targets_c_pure = torch.cat([peptides_rev, eos_col], dim=1)
        targets_n_pure = torch.cat([peptides_fwd, eos_col], dim=1)
        for b in range(B):
            L = int(target_lengths[b].item())
            if L < targets_c_pure.shape[1]:
                targets_c_pure[b, L] = self.eos_idx
                targets_n_pure[b, L] = self.eos_idx

        max_states = 16 if eval_mode is None else None
        if self.open_dual_only:
            sched = sample_open_dual_schedule(
                peptides_fwd=peptides_fwd,
                target_lengths=target_lengths,
                precursors=precursors,
                res_masses=self.res_masses,
                eos_idx=self.eos_idx,
                max_states=max_states,
                eval_mode=eval_mode,
            )
        else:
            from fm_in12_dual_stream_v3_model import sample_uniform_triangle_schedule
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
            "sched_idx_c": sched["idx_c"],
            "sched_idx_n": sched["idx_n"],
        }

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
        vpn = tnp != 0
        vd = tcd != 0
        ce_cp = F.cross_entropy(lcp[vp], tcp[vp]) if vp.any() else torch.zeros((), dtype=torch.float32, device=lcp.device)
        ce_np = F.cross_entropy(lnp[vpn], tnp[vpn]) if vpn.any() else torch.zeros((), dtype=torch.float32, device=lnp.device)
        ce_cd = F.cross_entropy(lcd[vd], tcd[vd]) if vd.any() else torch.zeros((), dtype=torch.float32, device=lcd.device)
        ce_nd = F.cross_entropy(lnd[vd], tnd[vd]) if vd.any() else torch.zeros((), dtype=torch.float32, device=lnd.device)

        ce_sum = ce_cp + ce_np + ce_cd + ce_nd
        total = (1.0 - self.ctc_lambda) * ce_sum + (self.ctc_lambda * ctc_loss if self.use_nar else 0.0)

        stats = {
            "cp": float(ce_cp.item()),
            "np": float(ce_np.item()),
            "cd": float(ce_cd.item()),
            "nd": float(ce_nd.item()),
            "ctc": float(ctc_loss.item()),
        }
        return total, stats
