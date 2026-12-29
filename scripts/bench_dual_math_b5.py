"""Rigorous beam=5 verification benchmark for mathematically derived dual-end decoding rules.

Strictly fixes beam_size=5 (no larger beam!) and compares on the exact same SymDualSpec ckpt:
  1. best_end_dual   : baseline (max(lp_c) vs max(lp_n), hard -inf kill, dual path score)
  2. joint_dual      : no hard kill, C & N compete in topk(5) under dual path score
  3. margin_dual     : log-odds margin M_d = log p_1 - log p_2 end selection, dual path score
  4. entropy_dual    : min-entropy -H(p_d) end selection, dual path score
  5. margin_canon    : log-odds margin (on pure) + EXACT path-invariant S_canon(u,v) = log P_N(u) + log P_C(v)
  6. entropy_canon   : min-entropy (on pure) + EXACT path-invariant S_canon(u,v)
  7. joint_canon     : no hard kill + EXACT path-invariant S_canon(u,v)
  8. joint_hybrid    : no hard kill + 0.5*(lp_pure + lp_dual) step score
  9. c_only / n_only : single-end baselines (beam=5)

Also measures for EVERY mode:
  - beam0 pep_recall (NO rescoring!)
  - bidir pep_recall (0.5*(log P_C + log P_N) over the 5 beams)
  - oracle@5
  - all5_empty
  - exact mean(len_c / (len_c + len_n)) branch balance!
  - paired McNemar vs c_only and best_end_dual!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import erfc, sqrt
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dual_stream_knapsack_beam_search import DualStreamKnapsackBeamSearchDecoder
from evaluate_all import parse_unimod_tokens
from instanovo.constants import CARBON_MASS_DELTA, H2O_MASS, LEGACY_PTM_TO_UNIMOD, PrecursorDimension


def norm_seq(s: str) -> str:
    for a, b in LEGACY_PTM_TO_UNIMOD.items():
        s = (s or "").replace(a, b)
    return s
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor
from sym_dual_spec_v1fix_model import SymDualSpec


def _score_step_both(
    model: SymDualSpec,
    y_c: Optional[torch.Tensor],
    len_c: torch.Tensor,
    y_n: Optional[torch.Tensor],
    len_n: torch.Tensor,
    delta_m: torch.Tensor,
    precursors: torch.Tensor,
    mem: Dict[str, torch.Tensor],
    mass_c: torch.Tensor,
    mass_n: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single forward returning (lp_c_dual, lp_n_dual, lp_c_pure, lp_n_pure)."""
    B = mem["x_c_mem"].shape[0]
    b_idx = torch.arange(B, device=mem["x_c_mem"].device)
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (model.use_bf16 and mem["x_c_mem"].is_cuda) else torch.amp.autocast("cuda", enabled=False)
    with ctx:
        h_c_all = model.forward_stream_states(
            "c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_c, precursors, add_bos=(y_c is not None)
        )
        h_n_all = model.forward_stream_states(
            "n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], y_n, precursors, add_bos=(y_n is not None)
        )
        h_c_cur = h_c_all[b_idx, len_c].unsqueeze(1)
        h_n_cur = h_n_all[b_idx, len_n].unsqueeze(1)
        dm_u = delta_m.float().unsqueeze(1)
        mc_u = mass_c.float().unsqueeze(1)
        mn_u = mass_n.float().unsqueeze(1)

        # Pure logits (with phys_kernel matching score_pure_directions!)
        lc_p = model.c_head(h_c_cur)
        ln_p = model.n_head(h_n_cur)
        if model.use_phys_kernel and model.phys_kernel is not None:
            lc_p, ln_p = model.phys_kernel(
                lc_p, ln_p, mc_u, mn_u, precursors[:, 0], mem["mz_da"], mem["r_k"], mem["pad_mask"]
            )
        # Dual logits
        lc_d, ln_d = model._run_meeting(h_c_cur, h_n_cur, dm_u, mc_u, mn_u, precursors, mem)

    return (
        torch.log_softmax(lc_d[:, 0, :].float(), dim=-1),
        torch.log_softmax(ln_d[:, 0, :].float(), dim=-1),
        torch.log_softmax(lc_p[:, 0, :].float(), dim=-1),
        torch.log_softmax(ln_p[:, 0, :].float(), dim=-1),
    )


def _init_both(
    model: SymDualSpec,
    spectra: torch.Tensor,
    precursors: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (model.use_bf16 and spectra.is_cuda) else torch.amp.autocast("cuda", enabled=False)
    with ctx:
        mem = model.encode_memories(spectra, precursors, None)
        h_c0 = model.forward_stream_states("c", mem["x_c_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors, add_bos=False)[:, -1:, :]
        h_n0 = model.forward_stream_states("n", mem["x_n_mem"], mem["x_mask"], mem["h_nar"], mem["nar_mask"], None, precursors, add_bos=False)[:, -1:, :]
        dm0 = (precursors[:, 0:1].float() - H2O_MASS).clamp(min=0.0)
        z0 = torch.zeros_like(dm0)
        lc_p = model.c_head(h_c0)
        ln_p = model.n_head(h_n0)
        if model.use_phys_kernel and model.phys_kernel is not None:
            lc_p, ln_p = model.phys_kernel(
                lc_p, ln_p, z0, z0, precursors[:, 0], mem["mz_da"], mem["r_k"], mem["pad_mask"]
            )
        lc_d, ln_d = model._run_meeting(h_c0, h_n0, dm0, z0, z0, precursors, mem)
    return (
        mem,
        torch.log_softmax(lc_d[:, 0, :].float(), dim=-1),
        torch.log_softmax(ln_d[:, 0, :].float(), dim=-1),
        torch.log_softmax(lc_p[:, 0, :].float(), dim=-1),
        torch.log_softmax(ln_p[:, 0, :].float(), dim=-1),
    )


def _compute_margin(lp_filt: torch.Tensor) -> torch.Tensor:
    """Exact log-odds margin log p_(1) - log p_(2) over valid knapsack tokens.
    Single valid token -> +1e6 (deterministic forced move). No valid token -> -1e6.
    """
    top2 = lp_filt.topk(2, dim=-1).values  # (N, 2)
    has1 = torch.isfinite(top2[:, 0])
    has2 = torch.isfinite(top2[:, 1])
    margin = torch.full((lp_filt.shape[0],), -1e6, device=lp_filt.device, dtype=lp_filt.dtype)
    only1 = has1 & (~has2)
    both = has1 & has2
    margin[only1] = 1e6
    margin[both] = top2[both, 0] - top2[both, 1]
    return margin


def _compute_neg_entropy(lp_filt: torch.Tensor) -> torch.Tensor:
    """Negative entropy -H(p_filt) over valid knapsack tokens (renormalized over valid set).
    Single valid token -> 0.0 (max certainty). No valid token -> -1e6.
    """
    valid = torch.isfinite(lp_filt)
    n_val = valid.sum(dim=-1)
    out = torch.full((lp_filt.shape[0],), -1e6, device=lp_filt.device, dtype=lp_filt.dtype)
    ok = n_val > 0
    if ok.any():
        sub = lp_filt[ok]
        lse = torch.logsumexp(sub, dim=-1, keepdim=True)
        logp = sub - lse
        p = torch.where(valid[ok], logp.exp(), torch.zeros_like(logp))
        logp_safe = torch.where(valid[ok], logp, torch.zeros_like(logp))
        out[ok] = (p * logp_safe).sum(dim=-1)  # <= 0, higher is more certain
    return out


@torch.no_grad()
def decode_mode(
    dec: DualStreamKnapsackBeamSearchDecoder,
    spectra: torch.Tensor,
    precursors: torch.Tensor,
    mode: str,
    beam_size: int = 5,
    max_length: int = 42,
    mass_tolerance: float = 5e-5,
    max_isotope: int = 1,
) -> Dict[str, Any]:
    assert beam_size == 5, f"Strictly fixed beam_size=5, got {beam_size}"
    model: SymDualSpec = dec.model  # type: ignore[assignment]
    batch_size = spectra.shape[0]
    eff_bs = batch_size * beam_size
    device = spectra.device
    V = dec.vocab_size

    res_masses_f64 = dec.residue_masses.to(device)
    p_safe = precursors.clone()
    p_safe[:, 1] = p_safe[:, 1].clamp(1.0, 10.0)

    mem_raw, lcd0, lnd0, lcp0, lnp0 = _init_both(model, spectra, p_safe)
    mem_exp = {
        k: v.repeat_interleave(beam_size, dim=0) if isinstance(v, torch.Tensor) else v
        for k, v in mem_raw.items()
    }
    prec_exp = p_safe.repeat_interleave(beam_size, dim=0)
    prec_mass = prec_exp[:, PrecursorDimension.PRECURSOR_MASS.value].to(dec.float_dtype)
    target_mass = prec_mass - H2O_MASS
    mass_tol_delta = (mass_tolerance * 10**6) * prec_mass * 1e-6

    mass_n = torch.zeros((eff_bs,), dtype=dec.float_dtype, device=device)
    mass_c = torch.zeros((eff_bs,), dtype=dec.float_dtype, device=device)
    len_n = torch.zeros((eff_bs,), dtype=torch.long, device=device)
    len_c = torch.zeros((eff_bs,), dtype=torch.long, device=device)
    log_probs = torch.zeros((eff_bs,), dtype=torch.float32, device=device)
    dead_beams = torch.zeros((eff_bs,), dtype=torch.bool, device=device)

    beam_seq_n: List[List[int]] = [[] for _ in range(eff_bs)]
    beam_seq_c: List[List[int]] = [[] for _ in range(eff_bs)]
    completed_map: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(batch_size)]

    term_idx = dec.terminal_residue_indices.to(device)
    supp_idx = dec.suppressed_residue_indices.to(device)
    term_mask_v = torch.zeros((V,), dtype=torch.bool, device=device)
    if term_idx.numel() > 0:
        term_mask_v[term_idx] = True

    # Mode decomposition: (branch_rule, score_source)
    MODE_MAP = {
        "best_end_dual": ("best_end", "dual"),
        "joint_dual": ("joint", "dual"),
        "margin_dual": ("margin", "dual"),
        "entropy_dual": ("entropy", "dual"),
        "best_end_canon": ("best_end", "pure"),
        "joint_canon": ("joint", "pure"),
        "margin_canon": ("margin", "pure"),
        "entropy_canon": ("entropy", "pure"),
        "joint_hybrid": ("joint", "hybrid"),
        "margin_hybrid": ("margin", "hybrid"),
        "c_only": ("c_only", "dual"),
        "n_only": ("n_only", "dual"),
        "c_only_pure": ("c_only", "pure"),
        "n_only_pure": ("n_only", "pure"),
    }
    branch_rule, score_src = MODE_MAP[mode]

    def _pick_src(lcd, lnd, lcp, lnp):
        if score_src == "dual":
            return lcd, lnd
        elif score_src == "pure":
            return lcp, lnp
        else:  # hybrid
            return 0.5 * (lcd + lcp), 0.5 * (lnd + lnp)

    for step in range(max_length):
        if dead_beams.all():
            break

        all_done = True
        for b in range(batch_size):
            valid_hits = [v["lp"] for v in completed_map[b].values() if v["meets"]]
            if len(valid_hits) < beam_size:
                all_done = False
                break
            valid_hits.sort(reverse=True)
            kth_score = valid_hits[beam_size - 1]
            active_slice = ~dead_beams[b * beam_size : (b + 1) * beam_size]
            if active_slice.any():
                max_act = float(log_probs[b * beam_size : (b + 1) * beam_size][active_slice].max().item())
                if max_act > kth_score:
                    all_done = False
                    break
        if all_done:
            break

        remaining_mass = target_mass - (mass_n + mass_c)

        if step == 0:
            lcd = lcd0.repeat_interleave(beam_size, dim=0)
            lnd = lnd0.repeat_interleave(beam_size, dim=0)
            lcp = lcp0.repeat_interleave(beam_size, dim=0)
            lnp = lnp0.repeat_interleave(beam_size, dim=0)
        else:
            max_c = int(len_c.max().item())
            max_n = int(len_n.max().item())
            y_c = torch.zeros((eff_bs, max_c), dtype=torch.long, device=device) if max_c > 0 else None
            y_n = torch.zeros((eff_bs, max_n), dtype=torch.long, device=device) if max_n > 0 else None
            for bi in range(eff_bs):
                if beam_seq_c[bi]:
                    y_c[bi, : len(beam_seq_c[bi])] = torch.tensor(beam_seq_c[bi], dtype=torch.long, device=device)
                if beam_seq_n[bi]:
                    y_n[bi, : len(beam_seq_n[bi])] = torch.tensor(beam_seq_n[bi], dtype=torch.long, device=device)
            lcd, lnd, lcp, lnp = _score_step_both(
                model, y_c, len_c, y_n, len_n, remaining_mass, prec_exp, mem_exp, mass_c, mass_n
            )

        lp_c, lp_n = _pick_src(lcd, lnd, lcp, lnp)

        meets_prec = torch.zeros((eff_bs,), dtype=torch.bool, device=device)
        adj_remaining = remaining_mass.clone()
        for j in range(0, max_isotope + 1):
            iso = CARBON_MASS_DELTA * j
            hit = ((remaining_mass - iso) < mass_tol_delta) & ((remaining_mass - iso) > -mass_tol_delta)
            meets_prec = meets_prec | hit
            if hit.any() and j > 0:
                adj_remaining[hit] = remaining_mass[hit] - iso

        allow_neg_n = len_n == 0
        valid_base = dec._valid_branch_mask(adj_remaining, mass_tol_delta, allow_neg_n, max_isotope)

        lp_c_filt = lp_c.clone()
        lp_n_filt = lp_n.clone()
        lp_c_filt[~valid_base] = -float("inf")
        lp_n_filt[~valid_base] = -float("inf")
        for mat in (lp_c_filt, lp_n_filt):
            mat[:, dec.pad_idx] = -float("inf")
            mat[:, dec.sos_idx] = -float("inf")
            mat[:, dec.eos_idx] = -float("inf")
            if supp_idx.numel() > 0:
                mat[:, supp_idx] = -float("inf")
        if dec.disable_terminal_residues_anywhere and term_idx.numel() > 0:
            lp_c_filt[:, term_idx] = -float("inf")
            has_n = len_n > 0
            if has_n.any():
                lp_n_filt[has_n[:, None] & term_mask_v[None, :]] = -float("inf")

        active_meet = meets_prec & (~dead_beams)
        if active_meet.any():
            for bi in active_meet.nonzero(as_tuple=False).squeeze(-1).tolist():
                sp_idx = bi // beam_size
                full_ids = beam_seq_n[bi] + list(reversed(beam_seq_c[bi]))
                seq_toks = [model.residue_set.index_to_residue[x] for x in full_ids]
                seq_str = "".join(seq_toks)
                if seq_str:
                    sc_val = float(log_probs[bi].item())
                    prev = completed_map[sp_idx].get(seq_str)
                    if prev is None or sc_val > prev["lp"]:
                        completed_map[sp_idx][seq_str] = {
                            "lp": sc_val,
                            "meets": True,
                            "lc": len(beam_seq_c[bi]),
                            "ln": len(beam_seq_n[bi]),
                        }
            lp_c_filt[active_meet, :] = -float("inf")
            lp_n_filt[active_meet, :] = -float("inf")

        if dead_beams.any():
            lp_c_filt[dead_beams, :] = -float("inf")
            lp_n_filt[dead_beams, :] = -float("inf")

        if branch_rule == "best_end":
            choose_n = lp_n_filt.max(dim=-1).values > lp_c_filt.max(dim=-1).values
            lp_c_filt[choose_n, :] = -float("inf")
            lp_n_filt[~choose_n, :] = -float("inf")
        elif branch_rule == "margin":
            # Use pure-stream margin when score_src==pure, else filtered source margin
            mc = _compute_margin(lp_c_filt)
            mn = _compute_margin(lp_n_filt)
            choose_n = mn > mc
            lp_c_filt[choose_n, :] = -float("inf")
            lp_n_filt[~choose_n, :] = -float("inf")
        elif branch_rule == "entropy":
            ec = _compute_neg_entropy(lp_c_filt)
            en = _compute_neg_entropy(lp_n_filt)
            choose_n = en > ec
            lp_c_filt[choose_n, :] = -float("inf")
            lp_n_filt[~choose_n, :] = -float("inf")
        elif branch_rule == "joint":
            pass
        elif branch_rule == "c_only":
            lp_n_filt[:, :] = -float("inf")
        elif branch_rule == "n_only":
            lp_c_filt[:, :] = -float("inf")
        else:
            raise ValueError(branch_rule)

        joint_lp = torch.cat([lp_c_filt, lp_n_filt], dim=-1)
        cand_scores = (log_probs[:, None] + joint_lp).view(batch_size, beam_size, 2 * V)
        if step == 0 and beam_size > 1:
            cand_scores[:, 1:, :] = -float("inf")

        flat_scores = cand_scores.view(batch_size, beam_size * 2 * V)
        top_pool = min(beam_size * 12, beam_size * 2 * V)
        pool_vals, pool_idxs = flat_scores.topk(top_pool, dim=-1)

        chosen_parent, chosen_is_n, chosen_tok, chosen_step_lp, chosen_dead = [], [], [], [], []
        new_seq_n, new_seq_c = [], []

        for b in range(batch_size):
            dedup_seen = set()
            picked = 0
            for val, idx in zip(pool_vals[b].tolist(), pool_idxs[b].tolist()):
                if val == -float("inf"):
                    break
                local_beam = idx // (2 * V)
                action = idx % (2 * V)
                is_n = action >= V
                tok = action - V if is_n else action
                p_idx = b * beam_size + local_beam
                sn = list(beam_seq_n[p_idx])
                sc = list(beam_seq_c[p_idx])
                if is_n:
                    sn.append(tok)
                else:
                    sc.append(tok)
                key = (tuple(sn), tuple(sc))
                if key in dedup_seen:
                    continue
                dedup_seen.add(key)
                chosen_parent.append(p_idx)
                chosen_is_n.append(is_n)
                chosen_tok.append(tok)
                chosen_step_lp.append(float(joint_lp[p_idx, action].item()))
                chosen_dead.append(False)
                new_seq_n.append(sn)
                new_seq_c.append(sc)
                picked += 1
                if picked == beam_size:
                    break
            while picked < beam_size:
                p_idx = b * beam_size
                chosen_parent.append(p_idx)
                chosen_is_n.append(False)
                chosen_tok.append(dec.pad_idx)
                chosen_step_lp.append(0.0)
                chosen_dead.append(True)
                new_seq_n.append(list(beam_seq_n[p_idx]))
                new_seq_c.append(list(beam_seq_c[p_idx]))
                picked += 1

        parent_t = torch.tensor(chosen_parent, dtype=torch.long, device=device)
        tok_t = torch.tensor(chosen_tok, dtype=torch.long, device=device)
        is_n_t = torch.tensor(chosen_is_n, dtype=torch.bool, device=device)
        step_lp_t = torch.tensor(chosen_step_lp, dtype=torch.float32, device=device)
        dead_beams = torch.tensor(chosen_dead, dtype=torch.bool, device=device)

        mass_n = mass_n[parent_t]
        mass_c = mass_c[parent_t]
        len_n = len_n[parent_t]
        len_c = len_c[parent_t]
        log_probs = log_probs[parent_t]

        is_res = ~dead_beams
        tok_mass = torch.where(is_res, res_masses_f64[tok_t], torch.zeros_like(mass_n))
        mass_n = torch.where(is_n_t, mass_n + tok_mass, mass_n)
        mass_c = torch.where(~is_n_t, mass_c + tok_mass, mass_c)
        len_n = len_n + (is_res & is_n_t).long()
        len_c = len_c + (is_res & (~is_n_t)).long()
        log_probs = log_probs + torch.where(is_res, step_lp_t, torch.zeros_like(step_lp_t))
        beam_seq_n = new_seq_n
        beam_seq_c = new_seq_c

    # Flush remaining beams
    remaining_mass = target_mass - (mass_n + mass_c)
    for bi in range(eff_bs):
        if dead_beams[bi]:
            continue
        sp_idx = bi // beam_size
        rem = float(remaining_mass[bi].item())
        meets = any(abs(rem - CARBON_MASS_DELTA * j) < float(mass_tol_delta[bi].item()) for j in range(max_isotope + 1))
        if not meets and not dec.keep_invalid_mass_sequences:
            continue
        full_ids = beam_seq_n[bi] + list(reversed(beam_seq_c[bi]))
        seq_toks = [model.residue_set.index_to_residue[x] for x in full_ids]
        seq_str = "".join(seq_toks)
        if seq_str:
            sc_val = float(log_probs[bi].item())
            prev = completed_map[sp_idx].get(seq_str)
            if prev is None or (meets and not prev["meets"]) or (meets == prev["meets"] and sc_val > prev["lp"]):
                completed_map[sp_idx][seq_str] = {
                    "lp": sc_val,
                    "meets": meets,
                    "lc": len(beam_seq_c[bi]),
                    "ln": len(beam_seq_n[bi]),
                }

    # Build top-5 + bidir rescore
    out_beams, out_bidir, out_lc, out_ln = [], [], [], []
    sc_grid, sn_grid = [[] for _ in range(batch_size)], [[] for _ in range(batch_size)]
    cand_strs = [["" for _ in range(beam_size)] for _ in range(batch_size)]

    for b in range(batch_size):
        items = sorted(completed_map[b].items(), key=lambda kv: (kv[1]["meets"], kv[1]["lp"]), reverse=True)[:beam_size]
        for k, (seq_s, meta) in enumerate(items):
            cand_strs[b][k] = seq_s
        out_lc.append(items[0][1]["lc"] if items else 0)
        out_ln.append(items[0][1]["ln"] if items else 0)

    for k in range(beam_size):
        sk = [cand_strs[b][k] for b in range(batch_size)]
        sc_k, sn_k = model.score_pure_directions(sk, p_safe, mem_raw)
        for b in range(batch_size):
            sc_grid[b].append(sc_k[b])
            sn_grid[b].append(sn_k[b])

    for b in range(batch_size):
        bs = cand_strs[b]
        bidir = [0.5 * (sc_grid[b][k] + sn_grid[b][k]) if bs[k] else -1e9 for k in range(beam_size)]
        best_bd = max(range(beam_size), key=lambda k: bidir[k])
        out_beams.append(bs)
        out_bidir.append(bs[best_bd])

    return {"beams": out_beams, "bidir": out_bidir, "lc": out_lc, "ln": out_ln}


def mcnemar_p(w1: int, w2: int) -> float:
    n = w1 + w2
    if n == 0:
        return 1.0
    z = (abs(w1 - w2) - 1.0) / sqrt(n)
    return erfc(max(0.0, z) / sqrt(2.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", choices=["nine", "hcfm"], required=True)
    ap.add_argument("--input_parquet", required=True)
    ap.add_argument("--species", default="bacillus_subtilis")
    ap.add_argument("--limit", type=int, default=2000, help="Subset size (use 0 for full)")
    ap.add_argument("--n_peaks", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--modes", nargs="+", default=[
        "best_end_dual", "joint_dual", "margin_dual", "entropy_dual",
        "margin_canon", "entropy_canon", "joint_canon", "joint_hybrid",
        "c_only", "c_only_pure", "n_only_pure",
    ])
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})
    M = Metrics(rs, isotope_error_range=(0, 1))

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cargs = ckpt.get("args", {})
    model = SymDualSpec(
        residue_set=rs, fm_ckpt=None, decoder_mode=ckpt.get("decoder_mode", "shared"),
        use_nar=(not bool(cargs.get("no_nar", False))),
        use_phys_refiner=(not bool(cargs.get("no_phys_refiner", False))),
        use_coord=(not bool(cargs.get("no_coord", False))),
        use_phys_kernel=(not bool(cargs.get("no_phys_kernel", False))),
    ).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    kn = Knapsack.from_file(str(ROOT / "knapsack_fm_v0.1.0"))
    dec = DualStreamKnapsackBeamSearchDecoder(model, kn)

    proc = DownstreamDeNovoDataProcessor(
        residue_set=rs, n_peaks=args.n_peaks, min_mz=50.0, max_mz=2500.0,
        min_intensity=1e-6, remove_precursor_tol=2.0, use_spectrum_utils=False,
        normalize_mz=True, peak_ordering="sorted", annotated=False,
        return_str=False, reverse_peptide=True, add_eos=False,
    )

    if args.dataset == "hcfm":
        ds = load_dataset("parquet", data_files=args.input_parquet, split="train")
        if args.limit > 0:
            ds = ds.select(range(min(args.limit, len(ds))))
        truths = [ds[i]["sequence"] for i in range(len(ds))]
        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
            collate_fn=lambda b: proc.collate_fn([proc.process_row(dict(r)) for r in b]),
        )
    else:
        tbl = pq.read_table(args.input_parquet)
        tbl = tbl.filter(pc.equal(tbl["species"], args.species))
        raw = [{**r, "norm_sequence": norm_seq(r["sequence"])} for r in tbl.to_pylist()]
        if args.limit > 0:
            raw = raw[: min(args.limit, len(raw))]
        truths = [r["norm_sequence"] for r in raw]

        class _DS(torch.utils.data.Dataset):
            def __len__(self): return len(raw)
            def __getitem__(self, i):
                r = raw[i]
                return proc.process_row({
                    "mz_array": r["mz_array"], "intensity_array": r["intensity_array"],
                    "precursor_mz": float(r["precursor_mz"]), "precursor_charge": int(r["precursor_charge"]),
                    "sequence": r["norm_sequence"],
                })
        loader = DataLoader(_DS(), batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=proc.collate_fn)

    t_toks = [parse_unimod_tokens(t) for t in truths]
    N = len(truths)

    def ok(pred_s: str, tt: List[str]) -> bool:
        if not pred_s: return False
        pt = parse_unimod_tokens(pred_s)
        return bool(pt) and len(pt) == len(tt) and M._novor_match(tt, pt) == len(tt)

    # Pre-materialize batches to keep mode runs identical and fast
    batches = [(b["spectra"], b["precursors"]) for b in loader]

    summary: Dict[str, Any] = {"dataset": args.dataset, "species": args.species, "n": N, "beam_size": 5, "modes": {}}
    ok_b0_map, ok_bd_map = {}, {}

    print(f"\n=== bench_dual_math_b5: {args.dataset}/{args.species} N={N} beam=5 n_peaks={args.n_peaks} ===", flush=True)
    for mode in args.modes:
        t0 = time.time()
        all_b0, all_bd, all_or, all_emp = [], [], [], []
        tot_lc = tot_ln = 0
        ptr = 0
        for sp_cpu, pr_cpu in batches:
            sp = sp_cpu.to(device, non_blocking=True)
            pr = pr_cpu.to(device, non_blocking=True)
            res = decode_mode(dec, sp, pr, mode=mode, beam_size=5)
            for bi in range(sp.shape[0]):
                tt = t_toks[ptr]
                bs = res["beams"][bi]
                all_b0.append(ok(bs[0], tt))
                all_bd.append(ok(res["bidir"][bi], tt))
                all_or.append(any(ok(x, tt) for x in bs))
                all_emp.append(not bool(bs[0]))
                tot_lc += res["lc"][bi]
                tot_ln += res["ln"][bi]
                ptr += 1
        dt = time.time() - t0
        a_b0, a_bd, a_or, a_emp = map(np.array, (all_b0, all_bd, all_or, all_emp))
        ok_b0_map[mode] = a_b0
        ok_bd_map[mode] = a_bd
        c_frac = tot_lc / max(1, tot_lc + tot_ln)
        rec = {
            "beam0": float(a_b0.mean()),
            "bidir": float(a_bd.mean()),
            "bidir_minus_beam0": float(a_bd.mean() - a_b0.mean()),
            "oracle": float(a_or.mean()),
            "empty": int(a_emp.sum()),
            "c_frac": float(c_frac),
            "sec": float(dt),
        }
        summary["modes"][mode] = rec
        print(
            f"  {mode:15s} | beam0={rec['beam0']*100:5.2f}% | bidir={rec['bidir']*100:5.2f}% "
            f"({rec['bidir_minus_beam0']*100:+5.2f}pp) | oracle={rec['oracle']*100:5.2f}% "
            f"| emp={rec['empty']:3d} | C%={c_frac*100:4.1f}% | {dt:5.1f}s",
            flush=True,
        )

    # Paired McNemar tests vs best_end_dual and c_only_pure
    summary["paired"] = {}
    for ref in ("best_end_dual", "c_only", "c_only_pure"):
        if ref not in ok_b0_map: continue
        summary["paired"][ref] = {}
        for mode in args.modes:
            if mode == ref: continue
            w1 = int((ok_b0_map[mode] & ~ok_b0_map[ref]).sum())
            w2 = int((~ok_b0_map[mode] & ok_b0_map[ref]).sum())
            summary["paired"][ref][mode] = {"beam0_diff_pp": float((ok_b0_map[mode].mean() - ok_b0_map[ref].mean()) * 100), "w": w1, "l": w2, "p": mcnemar_p(w1, w2)}

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
