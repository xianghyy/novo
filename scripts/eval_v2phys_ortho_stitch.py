"""Exact GPU scoring of Orthogonal Dual-End (C_only ∪ N_only) + Mass-Conservation U_stitch.

Uses the exact same checkpoint (e.g., SymDualSpecV2Phys) to:
  1. Form candidate pools per spectrum:
       - dual_5      : existing best_end_per_beam Top-5
       - c_only_5    : pure C->N beam=5 Top-5
       - n_only_5    : pure N->C beam=5 Top-5
       - cn_union_3  : C_top3 ∪ N_top3 (equal-ish budget)
       - cn_union_5  : C_top5 ∪ N_top5
       - cn_stitch_3 : C_top3 ∪ N_top3 ∪ U_stitch(N_top3, C_top3)
       - cn_stitch_5 : C_top5 ∪ N_top5 ∪ U_stitch(N_top5, C_top5)
       - dcn_stitch  : Dual_5 ∪ C_top5 ∪ N_top5 ∪ U_stitch(N_top5, C_top5)
  2. Score ONLY genuinely new stitched candidates via model.score_pure_directions()
     (using the EXACT same charge-aware 8-channel phys_kernel & bidir = 0.5*(sc+sn)).
  3. Evaluate ALL pools with official Metrics._novor_match (Pep Recall, AA_P, AA_R, AUPRC, R@5%err,
     oracle, McNemar paired tests, and HCFM NO-NTM fair subset).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import erfc, sqrt
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_dual_stream_v5 import norm_seq
from evaluate_all import parse_unimod_tokens
from instanovo.constants import CARBON_MASS_DELTA, H2O_MASS
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor
from sym_dual_spec_v2_phys_model import SymDualSpecV2Phys

PROTON = 1.00727646688


def tokenize_seq(s: str) -> List[str]:
    if not s:
        return []
    return parse_unimod_tokens(s)


def norm_key(s: str) -> str:
    return "".join(("L" if t == "I" else t) for t in tokenize_seq(s) if t != "-")


def mcnemar_exact_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    z = (abs(w - l) - 1.0) / sqrt(n)
    if z <= 0:
        return 1.0
    return float(erfc(z / sqrt(2.0)))


def find_stitched_candidates(
    c_beams: List[str],
    n_beams: List[str],
    prec_mz: float,
    charge: int,
    res_masses: Dict[str, float],
    existing_keys: Set[str],
    tol_ppm: float = 50.0,
    max_iso: int = 1,
) -> List[str]:
    """Exact two-pointer mass-conservation stitching over (N-prefix, C-suffix)."""
    m_target = prec_mz * charge - charge * PROTON - H2O_MASS
    tol_da = tol_ppm * 1e-6 * (m_target + H2O_MASS)

    def _mass(t: str) -> float:
        return float(res_masses.get(t, res_masses.get("L" if t == "I" else t, 0.0)))

    tok_c = [tokenize_seq(s) for s in c_beams if s]
    tok_n = [tokenize_seq(s) for s in n_beams if s]
    seen = set(existing_keys)
    out: List[str] = []

    for sn in tok_n:
        if len(sn) < 2:
            continue
        pref = [0.0]
        for t in sn:
            pref.append(pref[-1] + _mass(t))
        for sc in tok_c:
            if len(sc) < 2:
                continue
            suf = [0.0] * (len(sc) + 1)
            for j in range(len(sc) - 1, -1, -1):
                suf[j] = suf[j + 1] + _mass(sc[j])
            i, j = 1, 1
            while i < len(sn) and j < len(sc):
                s = pref[i] + suf[j]
                err0 = s - m_target
                err1 = err0 - CARBON_MASS_DELTA
                if abs(err0) <= tol_da or (max_iso >= 1 and abs(err1) <= tol_da):
                    cand_toks = sn[:i] + sc[j:]
                    if any(t.startswith("[") for t in cand_toks[1:]):
                        continue
                    cand_str = "".join(cand_toks)
                    ck = norm_key(cand_str)
                    if ck and ck not in seen:
                        seen.add(ck)
                        out.append(cand_str)
                if s < m_target - tol_da:
                    i += 1
                else:
                    j += 1
    return out


def compute_official_metrics(
    preds_str: List[str],
    lps: List[float],
    truths_str: List[str],
    oracles_ok: List[bool],
    rs: ResidueSet,
) -> Dict[str, Any]:
    M = Metrics(rs, isotope_error_range=(0, 1))
    t_toks = [parse_unimod_tokens(t) for t in truths_str]
    p_toks = [parse_unimod_tokens(p) for p in preds_str]
    scores = np.array(lps, dtype=float)
    match = np.array(
        [bool(pt) and len(pt) == len(tt) and M._novor_match(tt, pt) == len(tt) for tt, pt in zip(t_toks, p_toks)],
        dtype=bool,
    )
    order = np.argsort(-scores, kind="mergesort")
    m_ord = match[order].astype(float)
    tp = np.cumsum(m_ord)
    prec = tp / np.arange(1, len(m_ord) + 1)
    rec = tp / len(m_ord)
    auprc = float(np.sum((rec - np.concatenate([[0.0], rec[:-1]])) * prec))
    cum_err = np.cumsum(1 - m_ord.astype(int))
    ok_k = np.where((cum_err / np.arange(1, len(m_ord) + 1)) <= 0.05)[0]
    rec5 = float(m_ord[: int(ok_k[-1] + 1)].sum() / len(m_ord)) if len(ok_k) > 0 else 0.0
    aa_p, aa_r, _, _ = M.compute_precision_recall(truths_str, preds_str)
    n_empty = sum(1 for s in preds_str if not s)
    return {
        "n": len(truths_str),
        "pep_recall": float(match.mean()),
        "aa_precision": float(aa_p),
        "aa_recall": float(aa_r),
        "auprc": auprc,
        "r5": rec5,
        "oracle": float(np.mean(oracles_ok)),
        "empty": n_empty,
        "_flags": [bool(x) for x in match],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hcfm", "nine"], required=True)
    ap.add_argument("--input_parquet", required=True)
    ap.add_argument("--species", default="")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dual_parquet", nargs="+", required=True)
    ap.add_argument("--conly_parquet", nargs="+", required=True)
    ap.add_argument("--nonly_parquet", nargs="+", required=True)
    ap.add_argument("--n_peaks", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--tol_ppm", type=float, default=50.0)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})
    res_masses = dict(fm_meta["residues"])

    def load_map(paths: List[str]) -> Dict[int, Dict[str, Any]]:
        m: Dict[int, Dict[str, Any]] = {}
        for p in paths:
            d = pq.read_table(p).to_pydict()
            for i, idx in enumerate(d["orig_idx"]):
                m[int(idx)] = {
                    "truth": d["truth"][i] or "",
                    "charge": int(d["charge"][i]),
                    "precursor_mz": float(d["precursor_mz"][i]),
                    "pred_beam0": d["pred_beam0"][i] or "",
                    "lp_beam0": float(d["lp_beam0"][i]),
                    "beams": [d[f"beam_{k}"][i] or "" for k in range(5)],
                    "bidirs": [float(d[f"beam_bidir_{k}"][i]) for k in range(5)],
                    "purecs": [float(d[f"beam_purec_{k}"][i]) for k in range(5)],
                    "purens": [float(d[f"beam_puren_{k}"][i]) for k in range(5)],
                }
        return m

    md = load_map(args.dual_parquet)
    mc = load_map(args.conly_parquet)
    mn = load_map(args.nonly_parquet)
    idxs = sorted(set(md) & set(mc) & set(mn))
    print(f"[ORTHO] Aligned spectra: {len(idxs)}", flush=True)

    # Generate new stitched candidates for both (b=5) and (b=3)
    new_stitch_map: Dict[int, List[str]] = {}
    new_stitch3_set: Dict[int, Set[str]] = {}
    tot_s5 = tot_s3 = 0
    for idx in idxs:
        rc, rn = mc[idx], mn[idx]
        ex5 = {norm_key(s) for s in rc["beams"] + rn["beams"] if s}
        ex3 = {norm_key(s) for s in rc["beams"][:3] + rn["beams"][:3] if s}
        st5 = find_stitched_candidates(rc["beams"], rn["beams"], rc["precursor_mz"], rc["charge"], res_masses, ex5, tol_ppm=args.tol_ppm)
        st3 = find_stitched_candidates(rc["beams"][:3], rn["beams"][:3], rc["precursor_mz"], rc["charge"], res_masses, ex3, tol_ppm=args.tol_ppm)
        # Union st5 and st3 unique strings so we score each candidate once
        seen_k = {norm_key(s) for s in st5}
        merged = list(st5)
        for s in st3:
            k = norm_key(s)
            if k not in seen_k:
                seen_k.add(k)
                merged.append(s)
        new_stitch_map[idx] = merged
        new_stitch3_set[idx] = {norm_key(s) for s in st3}
        tot_s5 += len(st5)
        tot_s3 += len(st3)
    print(f"[ORTHO] Avg NEW stitched cands/spec: b5={tot_s5/len(idxs):.2f}, b3={tot_s3/len(idxs):.2f}", flush=True)

    # Load model to score ONLY spectra with >=1 new stitched candidate
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cargs = ckpt.get("args", {})
    model = SymDualSpecV2Phys(
        residue_set=rs,
        fm_ckpt=None,
        decoder_mode=ckpt.get("decoder_mode") or cargs.get("decoder_mode", "shared"),
        use_nar=(not bool(cargs.get("no_nar", False))),
        use_phys_refiner=(not bool(cargs.get("no_phys_refiner", False))),
        use_coord=(not bool(cargs.get("no_coord", False))),
        use_phys_kernel=(not bool(cargs.get("no_phys_kernel", False))),
    ).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)

    need_score = [idx for idx in idxs if new_stitch_map[idx]]
    print(f"[ORTHO] Spectra needing GPU stitch scoring: {len(need_score)}/{len(idxs)}", flush=True)
    stitch_scores: Dict[int, Dict[str, float]] = {}

    if need_score:
        proc = DownstreamDeNovoDataProcessor(
            residue_set=rs, n_peaks=args.n_peaks, min_mz=50.0, max_mz=2500.0,
            min_intensity=1e-6, remove_precursor_tol=2.0, use_spectrum_utils=False,
            normalize_mz=True, peak_ordering="sorted", annotated=False,
            return_str=False, reverse_peptide=True, add_eos=False,
        )
        if args.dataset == "hcfm":
            ds_all = load_dataset("parquet", data_files=args.input_parquet, split="train")
            raw_rows = {i: dict(ds_all[i]) for i in need_score}
        else:
            tbl = pq.read_table(args.input_parquet)
            tbl = tbl.filter(pc.equal(tbl["species"], args.species))
            pylist = tbl.to_pylist()
            raw_rows = {i: {**pylist[i], "sequence": norm_seq(pylist[i]["sequence"])} for i in need_score}

        t0 = time.time()
        for s0 in range(0, len(need_score), args.batch_size):
            b_idxs = need_score[s0 : s0 + args.batch_size]
            batch = proc.collate_fn([proc.process_row({
                "mz_array": raw_rows[i]["mz_array"],
                "intensity_array": raw_rows[i]["intensity_array"],
                "precursor_mz": float(raw_rows[i]["precursor_mz"]),
                "precursor_charge": int(raw_rows[i]["precursor_charge"]),
                "sequence": raw_rows[i]["sequence"],
            }) for i in b_idxs])
            sp = batch["spectra"].to(device, non_blocking=True)
            pr = batch["precursors"].to(device, non_blocking=True)
            pr[:, 1] = pr[:, 1].clamp(1.0, 10.0)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mem = model.encode_memories(sp, pr, None)
            # Score stitched candidates round-by-round (cap at 64/spec to avoid runaway OOM)
            max_c = min(64, max(len(new_stitch_map[i]) for i in b_idxs))
            for k in range(max_c):
                active = [pos for pos, i in enumerate(b_idxs) if k < len(new_stitch_map[i])]
                if not active:
                    break
                act_t = torch.tensor(active, dtype=torch.long, device=device)
                sub_mem = {mk: (mv[act_t] if isinstance(mv, torch.Tensor) else mv) for mk, mv in mem.items()}
                sub_pr = pr[act_t]
                c_strs = [new_stitch_map[b_idxs[pos]][k] for pos in active]
                sc_k, sn_k = model.score_pure_directions(c_strs, sub_pr, sub_mem)
                for pos, cs, sc_v, sn_v in zip(active, c_strs, sc_k, sn_k):
                    idx_i = b_idxs[pos]
                    stitch_scores.setdefault(idx_i, {})[cs] = 0.5 * (sc_v + sn_v)
            if (s0 // args.batch_size + 1) % 25 == 0 or s0 + args.batch_size >= len(need_score):
                print(f"  scored {min(s0+args.batch_size, len(need_score))}/{len(need_score)} ({time.time()-t0:.1f}s)", flush=True)

    # Build pools & score ALL with official Metrics._novor_match
    truths = [md[i]["truth"] for i in idxs]
    t_keys = [norm_key(t) for t in truths]
    pool_names = ["dual_5", "dual_b0", "c_only_5", "n_only_5", "cn_union_3", "cn_stitch_3", "cn_union_5", "cn_stitch_5", "dcn_union_5", "dcn_stitch_5"]
    preds_map: Dict[str, List[str]] = {p: [] for p in pool_names}
    lps_map: Dict[str, List[float]] = {p: [] for p in pool_names}
    or_map: Dict[str, List[bool]] = {p: [] for p in pool_names}

    for idx, tk in zip(idxs, t_keys):
        rd, rc, rn = md[idx], mc[idx], mn[idx]
        # dual_b0
        preds_map["dual_b0"].append(rd["pred_beam0"])
        lps_map["dual_b0"].append(rd["lp_beam0"])
        or_map["dual_b0"].append(tk in {norm_key(s) for s in rd["beams"] if s})

        def add_pool(pname: str, recs: List[Tuple[str, float]]):
            best_by_key: Dict[str, Tuple[str, float]] = {}
            for s, sc in recs:
                if not s:
                    continue
                k = norm_key(s)
                if not k:
                    continue
                if k not in best_by_key or sc > best_by_key[k][1]:
                    best_by_key[k] = (s, sc)
            if not best_by_key:
                preds_map[pname].append("")
                lps_map[pname].append(-1e9)
                or_map[pname].append(False)
            else:
                best_s, best_sc = max(best_by_key.values(), key=lambda kv: kv[1])
                preds_map[pname].append(best_s)
                lps_map[pname].append(best_sc)
                or_map[pname].append(tk in best_by_key)

        r_d5 = list(zip(rd["beams"], rd["bidirs"]))
        r_c5 = list(zip(rc["beams"], rc["bidirs"]))
        r_n5 = list(zip(rn["beams"], rn["bidirs"]))
        r_c3 = r_c5[:3]
        r_n3 = r_n5[:3]
        st_d = stitch_scores.get(idx, {})
        r_st5 = list(st_d.items())
        st3_k = new_stitch3_set[idx]
        r_st3 = [(s, sc) for s, sc in st_d.items() if norm_key(s) in st3_k]

        add_pool("dual_5", r_d5)
        add_pool("c_only_5", r_c5)
        add_pool("n_only_5", r_n5)
        add_pool("cn_union_3", r_c3 + r_n3)
        add_pool("cn_stitch_3", r_c3 + r_n3 + r_st3)
        add_pool("cn_union_5", r_c5 + r_n5)
        add_pool("cn_stitch_5", r_c5 + r_n5 + r_st5)
        add_pool("dcn_union_5", r_d5 + r_c5 + r_n5)
        add_pool("dcn_stitch_5", r_d5 + r_c5 + r_n5 + r_st5)

    results: Dict[str, Any] = {"n": len(idxs), "avg_new_stitch_b5": tot_s5 / len(idxs), "avg_new_stitch_b3": tot_s3 / len(idxs), "pools": {}, "mcnemar": {}}
    flags_cache: Dict[str, List[bool]] = {}
    for pname in pool_names:
        m = compute_official_metrics(preds_map[pname], lps_map[pname], truths, or_map[pname], rs)
        flags_cache[pname] = m.pop("_flags")
        results["pools"][pname] = m
        print(f"  {pname:14s} | pep={m['pep_recall']*100:5.2f}%  aa_p={m['aa_precision']*100:5.2f}%  aa_r={m['aa_recall']*100:5.2f}%  auprc={m['auprc']:.4f}  r5={m['r5']*100:5.2f}%  oracle={m['oracle']*100:5.2f}%  empty={m['empty']:3d}", flush=True)

    # Key paired McNemar tests
    for a, b in [
        ("cn_union_5", "dual_5"),
        ("cn_stitch_5", "cn_union_5"),
        ("cn_stitch_5", "dual_5"),
        ("cn_union_3", "dual_5"),
        ("cn_stitch_3", "cn_union_3"),
        ("c_only_5", "dual_5"),
        ("n_only_5", "dual_5"),
        ("dcn_stitch_5", "cn_union_5"),
    ]:
        fa, fb = flags_cache[a], flags_cache[b]
        w = sum(1 for x, y in zip(fa, fb) if x and not y)
        l = sum(1 for x, y in zip(fa, fb) if y and not x)
        diff = (results["pools"][a]["pep_recall"] - results["pools"][b]["pep_recall"]) * 100
        p = mcnemar_exact_p(w, l)
        results["mcnemar"][f"{a}_vs_{b}"] = {"diff_pp": diff, "w": w, "l": l, "p": p}
        print(f"  McNemar {a} vs {b}: {diff:+.2f} pp (w={w}, l={l}, p={p:.3g})", flush=True)

    # Fair NO-NTM subset for HCFM
    if args.dataset == "hcfm":
        ntm_toks = ("[UNIMOD:1]", "[UNIMOD:5]", "[UNIMOD:385]")
        keep = [i for i, t in enumerate(truths) if not any(nt in t for nt in ntm_toks)]
        results["no_ntm_n"] = len(keep)
        results["no_ntm"] = {}
        print(f"  [HCFM NO-NTM n={len(keep)}]", flush=True)
        for pname in ("dual_5", "c_only_5", "n_only_5", "cn_union_3", "cn_union_5", "cn_stitch_5"):
            sub_f = [flags_cache[pname][i] for i in keep]
            sub_o = [or_map[pname][i] for i in keep]
            results["no_ntm"][pname] = {"pep_recall": float(np.mean(sub_f)), "oracle": float(np.mean(sub_o))}
            print(f"    {pname:14s} | pep={np.mean(sub_f)*100:5.2f}%  oracle={np.mean(sub_o)*100:5.2f}%", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f"[ORTHO] Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
