"""Fast, exact Online Frontier Meeting (OFM) evaluation across 9-species (10k each) and HCFM (10k).

Runs true parallel dual-end frontier beam search (ZERO Coordinator, ZERO exposure bias):
  - Advances pure N->C and pure C->N frontier beams (beam_size=B_f) with active-beam compaction
    and single-side charge-aware 32-scalar phys_kernel.
  - Archives ALL intermediate prefixes (u, m_n, lp_n) and suffixes (v, m_c, lp_c).
  - Exact mass-bridge meeting: w = u || v whenever |m_n + m_c - M| <= 50ppm (+0/1 13C).
  - Evaluates in ONE pass (official Metrics._novor_match):
      dual_5 (loaded from saved v2phys parquet), c_only_5, n_only_5, cn_union_5,
      ofm_native_all, ofm_native_meet, ofm_bidir_meet10, ofm_bidir_all10, ofm_bidir_all10_ctc05.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from bisect import bisect_left
from math import erfc, sqrt
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dual_stream_knapsack_beam_search import DualStreamKnapsackBeamSearchDecoder
from eval_dual_stream_v5 import norm_seq
from evaluate_all import parse_unimod_tokens
from instanovo.constants import CARBON_MASS_DELTA, H2O_MASS, PrecursorDimension
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor
from sym_dual_spec_v2_phys_model import CO_MASS, NH3_MASS, PROTON_MASS, SymDualSpecV2Phys


def nk(s: str) -> str:
    return "".join(("L" if t == "I" else t) for t in parse_unimod_tokens(s) if t != "-")


def mcnemar_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    z = (abs(w - l) - 1.0) / sqrt(n)
    return 1.0 if z <= 0 else float(erfc(z / sqrt(2.0)))


@torch.no_grad()
def _apply_one_side_pk(
    model: SymDualSpecV2Phys,
    direction: str,
    logits: torch.Tensor,
    m_seq: torch.Tensor,
    precursors: torch.Tensor,
    mem: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Single-side ChargeAwareExpandedSpectralKernelHead (exact math, 2x faster than dummy pair)."""
    if not model.use_phys_kernel or model.phys_kernel is None:
        return logits
    pk = model.phys_kernel
    B, T, V = logits.shape
    rm = pk.res_masses.float().view(1, 1, V)
    mp = precursors[:, 0].float().view(B, 1, 1)
    pc_t = precursors[:, 1]
    charge_ge2 = pc_t >= 1.5
    charge_ge3 = pc_t >= 2.5
    has_z2 = bool(charge_ge2.any().item())
    has_z3 = bool(charge_ge3.any().item())
    if direction == "c":
        mc_neut = m_seq.float().unsqueeze(-1) + H2O_MASS + rm
        comp_b = mp - mc_neut
        ions = torch.stack([
            mc_neut + PROTON_MASS,
            0.5 * (mc_neut + 2.0 * PROTON_MASS),
            (mc_neut + 3.0 * PROTON_MASS) / 3.0,
            (mc_neut - H2O_MASS) + PROTON_MASS,
            (mc_neut - NH3_MASS) + PROTON_MASS,
            comp_b + PROTON_MASS,
            0.5 * (comp_b + 2.0 * PROTON_MASS),
            (comp_b + 3.0 * PROTON_MASS) / 3.0,
        ], dim=-1)
        delta = pk._score_channels_chunked(
            ions, mem["mz_da"], mem["r_k"], mem["pad_mask"],
            charge_ge2, charge_ge3, has_z2, has_z3,
            pk.log_sigma_c, pk.w_c, pk.CHG_REQ_C, t_chunk=1,
        )
    else:
        mn_neut = m_seq.float().unsqueeze(-1) + rm
        comp_y = mp - mn_neut
        ions = torch.stack([
            mn_neut + PROTON_MASS,
            0.5 * (mn_neut + 2.0 * PROTON_MASS),
            (mn_neut + 3.0 * PROTON_MASS) / 3.0,
            (mn_neut - CO_MASS) + PROTON_MASS,
            (mn_neut - H2O_MASS) + PROTON_MASS,
            comp_y + PROTON_MASS,
            0.5 * (comp_y + 2.0 * PROTON_MASS),
            (comp_y + 3.0 * PROTON_MASS) / 3.0,
        ], dim=-1)
        delta = pk._score_channels_chunked(
            ions, mem["mz_da"], mem["r_k"], mem["pad_mask"],
            charge_ge2, charge_ge3, has_z2, has_z3,
            pk.log_sigma_n, pk.w_n, pk.CHG_REQ_N, t_chunk=1,
        )
    return logits + delta.to(logits.dtype)


@torch.no_grad()
def pure_step_lp_alive(
    model: SymDualSpecV2Phys,
    direction: str,
    seqs: List[List[int]],
    lens: torch.Tensor,
    precursors: torch.Tensor,
    mem: Dict[str, torch.Tensor],
    alive_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute next-token log_softmax ONLY for alive beams (compacted batch)."""
    eff_bs = lens.shape[0]
    V = model.vocab_size
    out_full = torch.full((eff_bs, V), -float("inf"), dtype=torch.float32, device=lens.device)
    if alive_idx.numel() == 0:
        return out_full

    sub_list = alive_idx.tolist()
    sub_lens = lens[alive_idx]
    sub_seqs = [seqs[i] for i in sub_list]
    B_a = len(sub_list)
    device = lens.device
    max_l = int(sub_lens.max().item())
    if max_l == 0:
        pep = None
    else:
        pep = torch.zeros((B_a, max_l), dtype=torch.long, device=device)
        for bi, s in enumerate(sub_seqs):
            if s:
                pep[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

    sub_mem = {k: (v[alive_idx] if isinstance(v, torch.Tensor) else v) for k, v in mem.items()}
    sub_pr = precursors[alive_idx]
    x_mem = sub_mem["x_c_mem"] if direction == "c" else sub_mem["x_n_mem"]
    head = model.c_head if direction == "c" else model.n_head

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_all = model.forward_stream_states(
            direction, x_mem, sub_mem["x_mask"], sub_mem["h_nar"], sub_mem["nar_mask"], pep, sub_pr, add_bos=True
        )
        b_idx = torch.arange(B_a, device=device)
        logits = head(h_all[b_idx, sub_lens]).unsqueeze(1)
        if pep is not None:
            m_seq = F.pad(torch.cumsum(model.res_masses[pep], dim=1), (1, 0), value=0.0)[b_idx, sub_lens].unsqueeze(1)
        else:
            m_seq = torch.zeros((B_a, 1), dtype=torch.float32, device=device)
        logits = _apply_one_side_pk(model, direction, logits, m_seq, sub_pr, sub_mem).squeeze(1)

    out_full[alive_idx] = torch.log_softmax(logits.float(), dim=-1)
    return out_full


@torch.no_grad()
def run_pure_frontier_batch(
    model: SymDualSpecV2Phys,
    kn_dec: DualStreamKnapsackBeamSearchDecoder,
    direction: str,
    mem: Dict[str, torch.Tensor],
    precursors: torch.Tensor,
    beam_size: int = 5,
    max_length: int = 40,
    mass_tolerance: float = 5e-5,
    max_isotope: int = 1,
) -> Tuple[List[Dict[Tuple[int, ...], Tuple[float, float]]], List[Dict[Tuple[int, ...], float]]]:
    B = precursors.shape[0]
    eff_bs = B * beam_size
    device = precursors.device
    V = kn_dec.vocab_size
    res_m = kn_dec.residue_masses.to(device)
    term_idx = kn_dec.terminal_residue_indices.to(device)
    supp_idx = kn_dec.suppressed_residue_indices.to(device)
    term_mask_v = torch.zeros((V,), dtype=torch.bool, device=device)
    if term_idx.numel() > 0:
        term_mask_v[term_idx] = True

    p_safe = precursors.clone()
    p_safe[:, 1] = p_safe[:, 1].clamp(1.0, 10.0)
    mem_exp = {k: v.repeat_interleave(beam_size, dim=0) if isinstance(v, torch.Tensor) else v for k, v in mem.items()}
    prec_exp = p_safe.repeat_interleave(beam_size, dim=0)
    prec_mass = prec_exp[:, PrecursorDimension.PRECURSOR_MASS.value].to(kn_dec.float_dtype)
    target_mass = prec_mass - H2O_MASS
    tol_da = (mass_tolerance * 1e6) * prec_mass * 1e-6

    all_b0 = torch.arange(B, device=device)
    lp0 = pure_step_lp_alive(model, direction, [[] for _ in range(B)], torch.zeros((B,), dtype=torch.long, device=device), p_safe, mem, all_b0)

    mass = torch.zeros((eff_bs,), dtype=kn_dec.float_dtype, device=device)
    lens = torch.zeros((eff_bs,), dtype=torch.long, device=device)
    log_probs = torch.zeros((eff_bs,), dtype=torch.float32, device=device)
    dead = torch.zeros((eff_bs,), dtype=torch.bool, device=device)
    seqs: List[List[int]] = [[] for _ in range(eff_bs)]
    hist: List[Dict[Tuple[int, ...], Tuple[float, float]]] = [{} for _ in range(B)]
    done: List[Dict[Tuple[int, ...], float]] = [{} for _ in range(B)]
    sp_done_flag = [False] * B

    for step in range(max_length):
        if dead.all():
            break
        # Mark individually finished spectra so their beams stop consuming GPU compute immediately!
        for b in range(B):
            if sp_done_flag[b]:
                continue
            if len(done[b]) >= beam_size:
                kth = sorted(done[b].values(), reverse=True)[beam_size - 1]
                act = ~dead[b * beam_size : (b + 1) * beam_size]
                if (not act.any()) or float(log_probs[b * beam_size : (b + 1) * beam_size][act].max().item()) <= kth:
                    sp_done_flag[b] = True
                    dead[b * beam_size : (b + 1) * beam_size] = True
        if all(sp_done_flag):
            break

        rem = target_mass - mass
        meets = torch.zeros((eff_bs,), dtype=torch.bool, device=device)
        adj_rem = rem.clone()
        for j in range(max_isotope + 1):
            iso = CARBON_MASS_DELTA * j
            hit = ((rem - iso) < tol_da) & ((rem - iso) > -tol_da)
            meets = meets | hit
            if hit.any() and j > 0:
                adj_rem[hit] = rem[hit] - iso

        active_meet = meets & (~dead)
        if active_meet.any():
            for bi in active_meet.nonzero(as_tuple=False).squeeze(-1).tolist():
                sp_i = bi // beam_size
                key = tuple(seqs[bi])
                sc = float(log_probs[bi].item())
                if key and (key not in done[sp_i] or sc > done[sp_i][key]):
                    done[sp_i][key] = sc
            dead[active_meet] = True

        alive_idx = (~dead).nonzero(as_tuple=False).squeeze(-1)
        if alive_idx.numel() == 0:
            break

        if step == 0:
            lp = lp0.repeat_interleave(beam_size, dim=0)
        else:
            lp = pure_step_lp_alive(model, direction, seqs, lens, prec_exp, mem_exp, alive_idx)

        allow_neg = (lens == 0) if direction == "n" else torch.zeros((eff_bs,), dtype=torch.bool, device=device)
        valid = torch.zeros((eff_bs, V), dtype=torch.bool, device=device)
        valid[alive_idx] = kn_dec._valid_branch_mask(adj_rem[alive_idx], tol_da[alive_idx], allow_neg[alive_idx], max_isotope)
        lp_f = lp.clone()
        lp_f[~valid] = -float("inf")
        lp_f[:, kn_dec.pad_idx] = -float("inf")
        lp_f[:, kn_dec.sos_idx] = -float("inf")
        lp_f[:, kn_dec.eos_idx] = -float("inf")
        if supp_idx.numel() > 0:
            lp_f[:, supp_idx] = -float("inf")
        if term_idx.numel() > 0:
            if direction == "c":
                lp_f[:, term_idx] = -float("inf")
            else:
                has_n = lens > 0
                if has_n.any():
                    lp_f[has_n[:, None] & term_mask_v[None, :]] = -float("inf")

        cand_scores = (log_probs[:, None] + lp_f).view(B, beam_size, V)
        if step == 0 and beam_size > 1:
            cand_scores[:, 1:, :] = -float("inf")
        flat = cand_scores.view(B, beam_size * V)
        top_k = min(beam_size * 4, beam_size * V)
        vals, idxs = flat.topk(top_k, dim=-1)

        ch_parent, ch_tok, ch_slp, ch_dead = [], [], [], []
        new_seqs: List[List[int]] = []
        for b in range(B):
            seen_s: Set[Tuple[int, ...]] = set()
            picked = 0
            if not sp_done_flag[b]:
                for val, idx in zip(vals[b].tolist(), idxs[b].tolist()):
                    if val == -float("inf"):
                        break
                    lb = idx // V
                    tok = idx % V
                    p_i = b * beam_size + lb
                    ns = list(seqs[p_i]) + [tok]
                    kt = tuple(ns)
                    if kt in seen_s:
                        continue
                    seen_s.add(kt)
                    slp = float(lp_f[p_i, tok].item())
                    nm_val = float(mass[p_i].item() + res_m[tok].item())
                    nlp_val = float(log_probs[p_i].item() + slp)
                    prev_h = hist[b].get(kt)
                    if prev_h is None or nlp_val > prev_h[1]:
                        hist[b][kt] = (nm_val, nlp_val)
                    ch_parent.append(p_i)
                    ch_tok.append(tok)
                    ch_slp.append(slp)
                    ch_dead.append(False)
                    new_seqs.append(ns)
                    picked += 1
                    if picked == beam_size:
                        break
            while picked < beam_size:
                p_i = b * beam_size
                ch_parent.append(p_i)
                ch_tok.append(kn_dec.pad_idx)
                ch_slp.append(0.0)
                ch_dead.append(True)
                new_seqs.append(list(seqs[p_i]))
                picked += 1

        pt = torch.tensor(ch_parent, dtype=torch.long, device=device)
        tt = torch.tensor(ch_tok, dtype=torch.long, device=device)
        slpt = torch.tensor(ch_slp, dtype=torch.float32, device=device)
        dead = torch.tensor(ch_dead, dtype=torch.bool, device=device)
        mass = mass[pt] + torch.where(~dead, res_m[tt], torch.zeros_like(mass))
        lens = lens[pt] + (~dead).long()
        log_probs = log_probs[pt] + torch.where(~dead, slpt, torch.zeros_like(slpt))
        seqs = new_seqs

    return hist, done


def match_frontiers(
    hist_n: Dict[Tuple[int, ...], Tuple[float, float]],
    hist_c: Dict[Tuple[int, ...], Tuple[float, float]],
    done_n: Dict[Tuple[int, ...], float],
    done_c: Dict[Tuple[int, ...], float],
    prec_mz: float,
    charge: int,
    rs: ResidueSet,
    term_ids: Set[int],
    tol_ppm: float = 50.0,
    max_iso: int = 1,
) -> Tuple[Dict[str, Tuple[str, float]], Dict[str, Tuple[str, float]], List[str], List[str]]:
    PROTON = 1.00727646688
    m_target = prec_mz * charge - charge * PROTON - H2O_MASS
    tol_da = tol_ppm * 1e-6 * (m_target + H2O_MASS)
    i2r = rs.index_to_residue

    def ids_to_str(ids: Tuple[int, ...]) -> str:
        return "".join(i2r[x] for x in ids)

    meet_only: Dict[str, Tuple[str, float]] = {}
    all_pool: Dict[str, Tuple[str, float]] = {}

    cn_n = sorted(done_n.items(), key=lambda kv: -kv[1])[:5]
    cn_c = sorted(done_c.items(), key=lambda kv: -kv[1])[:5]
    n_top5_strs = [ids_to_str(k) for k, _ in cn_n if k]
    c_top5_strs = [ids_to_str(tuple(reversed(k))) for k, _ in cn_c if k]

    for ids_n, lp_n in done_n.items():
        s = ids_to_str(ids_n)
        k = nk(s)
        if k and (k not in all_pool or lp_n > all_pool[k][1]):
            all_pool[k] = (s, lp_n)

    for ids_c, lp_c in done_c.items():
        s = ids_to_str(tuple(reversed(ids_c)))
        k = nk(s)
        if k and (k not in all_pool or lp_c > all_pool[k][1]):
            all_pool[k] = (s, lp_c)

    c_items = sorted(((m_c, ids_c, lp_c) for ids_c, (m_c, lp_c) in hist_c.items() if ids_c), key=lambda x: x[0])
    c_masses = [x[0] for x in c_items]
    n_c = len(c_items)

    for ids_n, (m_n, lp_n) in hist_n.items():
        if not ids_n or n_c == 0:
            continue
        for j_iso in range(max_iso + 1):
            tgt = m_target + CARBON_MASS_DELTA * j_iso - m_n
            idx = bisect_left(c_masses, tgt - tol_da)
            while idx < n_c and c_masses[idx] <= tgt + tol_da:
                _, ids_c, lp_c = c_items[idx]
                idx += 1
                if any(x in term_ids for x in ids_c):
                    continue
                s = ids_to_str(ids_n + tuple(reversed(ids_c)))
                k = nk(s)
                if not k:
                    continue
                sc = lp_n + lp_c
                if k not in meet_only or sc > meet_only[k][1]:
                    meet_only[k] = (s, sc)
                if k not in all_pool or sc > all_pool[k][1]:
                    all_pool[k] = (s, sc)

    return meet_only, all_pool, c_top5_strs, n_top5_strs


@torch.no_grad()
def compute_ctc_logp(ctc_lp: torch.Tensor, seqs_str: List[str], rs: ResidueSet) -> List[float]:
    T = ctc_lp.shape[0]
    out = []
    for i, s in enumerate(seqs_str):
        if not s:
            out.append(-1e9)
            continue
        ids = rs.encode(rs.tokenize(s))
        L = len(ids)
        if L == 0 or L > T:
            out.append(-1e9)
            continue
        tgt = torch.tensor(ids, dtype=torch.long, device=ctc_lp.device)
        loss = F.ctc_loss(
            ctc_lp[:, i : i + 1, :], tgt,
            torch.tensor([T], dtype=torch.long, device=ctc_lp.device),
            torch.tensor([L], dtype=torch.long, device=ctc_lp.device),
            blank=0, reduction="none", zero_infinity=True,
        )
        v = float(-loss.item())
        out.append(v if np.isfinite(v) else -1e9)
    return out


def official_metrics(preds: List[str], lps: List[float], truths: List[str], or_flags: List[bool], rs: ResidueSet) -> Dict[str, Any]:
    M = Metrics(rs, isotope_error_range=(0, 1))
    tt_all = [parse_unimod_tokens(t) for t in truths]
    pt_all = [parse_unimod_tokens(p) for p in preds]
    match = np.array([bool(pt) and len(pt) == len(tt) and M._novor_match(tt, pt) == len(tt) for tt, pt in zip(tt_all, pt_all)], dtype=bool)
    scores = np.array(lps, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    m_ord = match[order].astype(float)
    tp = np.cumsum(m_ord)
    prec = tp / np.arange(1, len(m_ord) + 1)
    rec = tp / len(m_ord)
    auprc = float(np.sum((rec - np.concatenate([[0.0], rec[:-1]])) * prec))
    cum_err = np.cumsum(1 - m_ord.astype(int))
    ok_k = np.where((cum_err / np.arange(1, len(m_ord) + 1)) <= 0.05)[0]
    r5 = float(m_ord[: int(ok_k[-1] + 1)].sum() / len(m_ord)) if len(ok_k) > 0 else 0.0
    aa_p, aa_r, _, _ = M.compute_precision_recall(truths, preds)
    return {
        "n": len(truths),
        "pep_recall": float(match.mean()),
        "aa_precision": float(aa_p),
        "aa_recall": float(aa_r),
        "auprc": auprc,
        "r5": r5,
        "oracle": float(np.mean(or_flags)),
        "empty": int(sum(1 for s in preds if not s)),
        "_flags": [bool(x) for x in match],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dataset", choices=["nine", "hcfm"], required=True)
    ap.add_argument("--species", default="")
    ap.add_argument("--input_parquet", required=True)
    ap.add_argument("--dual_parquet", nargs="+", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10000)
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_peaks", type=int, default=200)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})
    term_ids = {i for i, r in enumerate(rs.vocab) if r not in rs.special_tokens and not r[0].isalpha()}

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = SymDualSpecV2Phys(
        residue_set=rs, fm_ckpt=None, decoder_mode="shared",
        use_nar=True, use_phys_refiner=True, use_coord=True, use_phys_kernel=True,
    ).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    kn = Knapsack.from_file(str(ROOT / "knapsack_fm_v0.1.0"))
    kn_dec = DualStreamKnapsackBeamSearchDecoder(model, kn)

    # Load saved dual_5 predictions for exact paired comparison
    dual_map: Dict[int, Dict[str, Any]] = {}
    for p in args.dual_parquet:
        d = pq.read_table(p).to_pydict()
        for i, idx in enumerate(d["orig_idx"]):
            dual_map[int(idx)] = {
                "truth": d["truth"][i] or "",
                "beams": [d[f"beam_{k}"][i] or "" for k in range(5)],
                "bidirs": [float(d[f"beam_bidir_{k}"][i]) for k in range(5)],
            }

    proc = DownstreamDeNovoDataProcessor(
        residue_set=rs, n_peaks=args.n_peaks, min_mz=50.0, max_mz=2500.0, min_intensity=1e-6,
        remove_precursor_tol=2.0, use_spectrum_utils=False, normalize_mz=True,
        peak_ordering="sorted", annotated=False, return_str=False, reverse_peptide=True, add_eos=False,
    )

    if args.dataset == "hcfm":
        ds = load_dataset("parquet", data_files=args.input_parquet, split="train")
        end = min(args.end, len(ds))
        idxs = list(range(args.start, end))
        rows = [dict(ds[i]) for i in idxs]
    else:
        tbl = pq.read_table(args.input_parquet)
        tbl = tbl.filter(pc.equal(tbl["species"], args.species))
        pylist = tbl.to_pylist()
        end = min(args.end, len(pylist))
        idxs = list(range(args.start, end))
        rows = [{**pylist[i], "sequence": norm_seq(pylist[i]["sequence"])} for i in idxs]

    pools = [
        "dual_5", "c_only_5", "n_only_5", "cn_union_5",
        "ofm_native_all", "ofm_native_meet",
        "ofm_bidir_meet10", "ofm_bidir_all10", "ofm_bidir_all10_ctc05",
    ]
    preds: Dict[str, List[str]] = {p: [] for p in pools}
    lps: Dict[str, List[float]] = {p: [] for p in pools}
    ors: Dict[str, List[bool]] = {p: [] for p in pools}
    truths: List[str] = []
    lengths: List[int] = []
    n_resc_meet = 0
    n_resc_long = 0
    n_long = 0

    print(f"[OFM-FULL:{args.name}] Starting {len(idxs)} spectra (bf={args.beam_size}, bs={args.batch_size})", flush=True)
    for s0 in range(0, len(idxs), args.batch_size):
        b_idxs = idxs[s0 : s0 + args.batch_size]
        b_rows = rows[s0 : s0 + args.batch_size]
        batch = proc.collate_fn([proc.process_row({
            "mz_array": r["mz_array"],
            "intensity_array": r["intensity_array"],
            "precursor_mz": float(r["precursor_mz"]),
            "precursor_charge": int(r["precursor_charge"]),
            "sequence": r["sequence"],
        }) for r in b_rows])
        sp = batch["spectra"].to(device, non_blocking=True)
        pr = batch["precursors"].to(device, non_blocking=True)
        pr[:, 1] = pr[:, 1].clamp(1.0, 10.0)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mem = model.encode_memories(sp, pr, None)
        ctc_lp = F.log_softmax(mem["nar_ctc_logits"].float(), dim=-1).transpose(0, 1)  # (T, B, V)

        hist_n, done_n = run_pure_frontier_batch(model, kn_dec, "n", mem, pr, beam_size=args.beam_size, max_length=40)
        hist_c, done_c = run_pure_frontier_batch(model, kn_dec, "c", mem, pr, beam_size=args.beam_size, max_length=40)

        # Collect unique candidate strings to score ONCE with pure_directions + CTC
        to_score: List[List[str]] = []
        per_meta = []
        for bi, (idx_i, r_raw) in enumerate(zip(b_idxs, b_rows)):
            meet_only, all_pool, c5, n5 = match_frontiers(
                hist_n[bi], hist_c[bi], done_n[bi], done_c[bi],
                float(r_raw["precursor_mz"]), int(r_raw["precursor_charge"]), rs, term_ids,
            )
            all_sorted = sorted(all_pool.items(), key=lambda kv: -kv[1][1])
            meet_sorted = sorted(meet_only.items(), key=lambda kv: -kv[1][1])
            all10 = [v[0] for _, v in all_sorted[:10]]
            meet10 = [v[0] for _, v in meet_sorted[:10]]
            # Score union of all10, meet10, c5, n5 without duplicates
            uniq: List[str] = []
            seen_u: Set[str] = set()
            for s in all10 + meet10 + c5 + n5:
                if s and s not in seen_u:
                    seen_u.add(s)
                    uniq.append(s)
            to_score.append(uniq)
            per_meta.append((idx_i, r_raw["sequence"], meet_only, all_pool, all_sorted, meet_sorted, all10, meet10, c5, n5))

        bi_sc: List[Dict[str, float]] = [{} for _ in range(len(b_idxs))]
        ct_sc: List[Dict[str, float]] = [{} for _ in range(len(b_idxs))]
        max_k = max((len(x) for x in to_score), default=0)
        for k in range(max_k):
            act = [bi for bi in range(len(b_idxs)) if k < len(to_score[bi])]
            if not act:
                break
            act_t = torch.tensor(act, dtype=torch.long, device=device)
            sub_mem = {mk: (mv[act_t] if isinstance(mv, torch.Tensor) else mv) for mk, mv in mem.items()}
            c_strs = [to_score[bi][k] for bi in act]
            sc_v, sn_v = model.score_pure_directions(c_strs, pr[act_t], sub_mem)
            ct_v = compute_ctc_logp(ctc_lp[:, act_t, :], c_strs, rs)
            for bi, cs, cv, nv, tv in zip(act, c_strs, sc_v, sn_v, ct_v):
                bi_sc[bi][cs] = 0.5 * (cv + nv)
                ct_sc[bi][cs] = tv

        for bi, (idx_i, t_str, meet_only, all_pool, all_sorted, meet_sorted, all10, meet10, c5, n5) in enumerate(per_meta):
            truths.append(t_str)
            tk = nk(t_str)
            L_t = len(parse_unimod_tokens(t_str))
            lengths.append(L_t)
            if L_t > 20:
                n_long += 1
            dm = dual_map[idx_i]

            def pick_best(cands_sc: List[Tuple[str, float]]) -> Tuple[str, float]:
                if not cands_sc:
                    return "", -1e9
                return max(cands_sc, key=lambda x: x[1])

            # 1. dual_5
            d_best, d_lp = pick_best([(s, sc) for s, sc in zip(dm["beams"], dm["bidirs"]) if s])
            preds["dual_5"].append(d_best); lps["dual_5"].append(d_lp)
            ors["dual_5"].append(tk in {nk(s) for s in dm["beams"] if s})

            # 2-4. c_only_5, n_only_5, cn_union_5
            c_best, c_lp = pick_best([(s, bi_sc[bi].get(s, -1e9)) for s in c5])
            n_best, n_lp = pick_best([(s, bi_sc[bi].get(s, -1e9)) for s in n5])
            cn_keys = {nk(s) for s in c5 + n5 if s}
            cn_best, cn_lp = pick_best([(s, bi_sc[bi].get(s, -1e9)) for s in c5 + n5])
            preds["c_only_5"].append(c_best); lps["c_only_5"].append(c_lp); ors["c_only_5"].append(tk in {nk(s) for s in c5})
            preds["n_only_5"].append(n_best); lps["n_only_5"].append(n_lp); ors["n_only_5"].append(tk in {nk(s) for s in n5})
            preds["cn_union_5"].append(cn_best); lps["cn_union_5"].append(cn_lp); ors["cn_union_5"].append(tk in cn_keys)

            # 5-6. native
            preds["ofm_native_all"].append(all_sorted[0][1][0] if all_sorted else "")
            lps["ofm_native_all"].append(all_sorted[0][1][1] if all_sorted else -1e9)
            ors["ofm_native_all"].append(tk in all_pool)

            preds["ofm_native_meet"].append(meet_sorted[0][1][0] if meet_sorted else "")
            lps["ofm_native_meet"].append(meet_sorted[0][1][1] if meet_sorted else -1e9)
            ors["ofm_native_meet"].append(tk in meet_only)

            # 7-9. bidir meet10 / all10 / all10+0.05*ctc
            bm_best, bm_lp = pick_best([(s, bi_sc[bi].get(s, -1e9)) for s in meet10])
            ba_best, ba_lp = pick_best([(s, bi_sc[bi].get(s, -1e9)) for s in all10])
            bc_best, bc_lp = pick_best([(s, bi_sc[bi].get(s, -1e9) + 0.05 * ct_sc[bi].get(s, -1e9)) for s in all10])
            preds["ofm_bidir_meet10"].append(bm_best); lps["ofm_bidir_meet10"].append(bm_lp); ors["ofm_bidir_meet10"].append(tk in {nk(s) for s in meet10})
            preds["ofm_bidir_all10"].append(ba_best); lps["ofm_bidir_all10"].append(ba_lp); ors["ofm_bidir_all10"].append(tk in {nk(s) for s in all10})
            preds["ofm_bidir_all10_ctc05"].append(bc_best); lps["ofm_bidir_all10_ctc05"].append(bc_lp); ors["ofm_bidir_all10_ctc05"].append(tk in {nk(s) for s in all10})

            if (tk in meet_only) and (tk not in cn_keys):
                n_resc_meet += 1
                if L_t > 20:
                    n_resc_long += 1

        done_cnt = min(s0 + args.batch_size, len(idxs))
        if done_cnt == len(idxs) or (s0 // args.batch_size + 1) % 10 == 0:
            dt = time.time() - t0
            print(f"  [{args.name}] {done_cnt}/{len(idxs)} ({dt:.1f}s, {done_cnt/dt:.2f} spec/s, peak={torch.cuda.max_memory_allocated()/1048576:.0f}MiB)", flush=True)

    # Official metrics
    res: Dict[str, Any] = {
        "name": args.name, "n": len(idxs), "elapsed_s": time.time() - t0,
        "new_interior_rescues_not_in_cn5": n_resc_meet,
        "new_interior_rescues_gt20": n_resc_long,
        "n_gt20": n_long,
        "pools": {}, "mcnemar": {},
    }
    flags: Dict[str, List[bool]] = {}
    for p in pools:
        m = official_metrics(preds[p], lps[p], truths, ors[p], rs)
        flags[p] = m.pop("_flags")
        res["pools"][p] = m
        print(f"  {p:22s} | pep={m['pep_recall']*100:5.2f}%  aa_p={m['aa_precision']*100:5.2f}%  aa_r={m['aa_recall']*100:5.2f}%  auprc={m['auprc']:.4f}  r5={m['r5']*100:5.2f}%  or={m['oracle']*100:5.2f}%  emp={m['empty']:3d}", flush=True)

    for a, b in [
        ("ofm_bidir_all10", "dual_5"),
        ("ofm_bidir_meet10", "dual_5"),
        ("ofm_bidir_all10", "c_only_5"),
        ("ofm_bidir_all10", "cn_union_5"),
        ("ofm_bidir_all10_ctc05", "cn_union_5"),
        ("ofm_bidir_all10_ctc05", "ofm_bidir_all10"),
        ("cn_union_5", "dual_5"),
    ]:
        w = sum(1 for x, y in zip(flags[a], flags[b]) if x and not y)
        l = sum(1 for x, y in zip(flags[a], flags[b]) if y and not x)
        dp = (res["pools"][a]["pep_recall"] - res["pools"][b]["pep_recall"]) * 100
        pv = mcnemar_p(w, l)
        res["mcnemar"][f"{a}_vs_{b}"] = {"diff_pp": dp, "w": w, "l": l, "p": pv}
        print(f"  McNemar {a} vs {b}: {dp:+.2f} pp (w={w}, l={l}, p={pv:.3g})", flush=True)

    # Length bucket summary (dual_5 vs c_only_5 vs cn_union_5 vs ofm_bidir_all10 + pool oracle)
    res["by_len"] = {}
    for lb, lo, hi in [("le10", 0, 10), ("11_15", 11, 15), ("16_20", 16, 20), ("gt20", 21, 999)]:
        sel = [i for i, L in enumerate(lengths) if lo <= L <= hi]
        if not sel:
            continue
        res["by_len"][lb] = {
            "n": len(sel),
            "dual_5": float(np.mean([flags["dual_5"][i] for i in sel])),
            "c_only_5": float(np.mean([flags["c_only_5"][i] for i in sel])),
            "cn_union_5": float(np.mean([flags["cn_union_5"][i] for i in sel])),
            "ofm_bidir_all10": float(np.mean([flags["ofm_bidir_all10"][i] for i in sel])),
            "ofm_all_oracle": float(np.mean([ors["ofm_native_all"][i] for i in sel])),
            "cn5_oracle": float(np.mean([ors["cn_union_5"][i] for i in sel])),
        }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"[OFM-FULL:{args.name}] DONE -> {args.out_json} ({time.time()-t0:.1f}s, new_meet_resc={n_resc_meet}, gt20={n_resc_long}/{n_long})", flush=True)


if __name__ == "__main__":
    main()
