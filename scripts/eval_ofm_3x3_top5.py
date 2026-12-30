"""Strict equal-budget OFM_3x3_top5 evaluation on BS 10k (sharded for fast 2-GPU run).

Runs true parallel dual-end frontier search with B_N = 3, B_C = 3 (ZERO Coordinator, ZERO CTC),
and strictly truncates the meeting candidate pool to Top-5 for bidirectional reranking (OFM_3x3_top5).
Also records Top-5 strict interior meetings, Top-6 (matching cn_union_3), and true independent
cn_union_3 (done_c_3 ∪ done_n_3) so every comparison is 100% apple-to-apple!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dual_stream_knapsack_beam_search import DualStreamKnapsackBeamSearchDecoder
from eval_dual_stream_v5 import norm_seq
from eval_ofm_full import (
    match_frontiers,
    mcnemar_p,
    nk,
    official_metrics,
    run_pure_frontier_batch,
)
from evaluate_all import parse_unimod_tokens
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor
from sym_dual_spec_v2_phys_model import SymDualSpecV2Phys

POOL_NAMES = [
    "dual_5",
    "c_only_5",
    "n_only_5",
    "cn_union_3",
    "ofm_3x3_native_all",
    "ofm_3x3_native_meet",
    "ofm_3x3_top5_all",
    "ofm_3x3_top5_meet",
    "ofm_3x3_top6_all",
]


def run_shard(args: argparse.Namespace) -> None:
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

    proc = DownstreamDeNovoDataProcessor(
        residue_set=rs, n_peaks=200, min_mz=50.0, max_mz=2500.0, min_intensity=1e-6,
        remove_precursor_tol=2.0, use_spectrum_utils=False, normalize_mz=True,
        peak_ordering="sorted", annotated=False, return_str=False, reverse_peptide=True, add_eos=False,
    )
    tbl = pq.read_table(args.input_parquet)
    tbl = tbl.filter(pc.equal(tbl["species"], args.species))
    pylist = tbl.to_pylist()
    end = min(args.end, len(pylist))
    idxs = list(range(args.start, end))

    out_recs: List[Dict[str, Any]] = []
    print(f"[OFM-3x3] Shard [{args.start},{end}) bf={args.beam_size} bs={args.batch_size}", flush=True)
    for s0 in range(0, len(idxs), args.batch_size):
        b_idxs = idxs[s0 : s0 + args.batch_size]
        b_rows = [{**pylist[i], "sequence": norm_seq(pylist[i]["sequence"])} for i in b_idxs]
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

        hist_n, done_n = run_pure_frontier_batch(model, kn_dec, "n", mem, pr, beam_size=args.beam_size, max_length=40)
        hist_c, done_c = run_pure_frontier_batch(model, kn_dec, "c", mem, pr, beam_size=args.beam_size, max_length=40)

        to_score: List[List[str]] = []
        meta = []
        for bi, (idx_i, r_raw) in enumerate(zip(b_idxs, b_rows)):
            meet_only, all_pool, c_top, n_top = match_frontiers(
                hist_n[bi], hist_c[bi], done_n[bi], done_c[bi],
                float(r_raw["precursor_mz"]), int(r_raw["precursor_charge"]), rs, term_ids,
            )
            c3 = c_top[: args.beam_size]
            n3 = n_top[: args.beam_size]
            all_sorted = sorted(all_pool.items(), key=lambda kv: -kv[1][1])
            meet_sorted = sorted(meet_only.items(), key=lambda kv: -kv[1][1])
            all6 = [v[0] for _, v in all_sorted[:6]]
            all5 = all6[:5]
            meet5 = [v[0] for _, v in meet_sorted[:5]]
            uniq: List[str] = []
            seen: Set[str] = set()
            for s in all6 + meet5 + c3 + n3:
                if s and s not in seen:
                    seen.add(s)
                    uniq.append(s)
            to_score.append(uniq)
            meta.append((idx_i, r_raw["sequence"], meet_only, all_pool, all_sorted, meet_sorted, all5, all6, meet5, c3, n3))

        bi_sc: List[Dict[str, float]] = [{} for _ in range(len(b_idxs))]
        max_k = max((len(x) for x in to_score), default=0)
        for k in range(max_k):
            act = [bi for bi in range(len(b_idxs)) if k < len(to_score[bi])]
            if not act:
                break
            act_t = torch.tensor(act, dtype=torch.long, device=device)
            sub_mem = {mk: (mv[act_t] if isinstance(mv, torch.Tensor) else mv) for mk, mv in mem.items()}
            c_strs = [to_score[bi][k] for bi in act]
            sc_v, sn_v = model.score_pure_directions(c_strs, pr[act_t], sub_mem)
            for bi, cs, cv, nv in zip(act, c_strs, sc_v, sn_v):
                bi_sc[bi][cs] = 0.5 * (cv + nv)

        for bi, (idx_i, t_str, meet_only, all_pool, all_sorted, meet_sorted, all5, all6, meet5, c3, n3) in enumerate(meta):
            tk = nk(t_str)
            def best_of(cs):
                if not cs: return "", -1e9
                return max(((s, bi_sc[bi].get(s, -1e9)) for s in cs), key=lambda x: x[1])
            cn3_p, cn3_lp = best_of(c3 + n3)
            a5_p, a5_lp = best_of(all5)
            m5_p, m5_lp = best_of(meet5)
            a6_p, a6_lp = best_of(all6)
            out_recs.append({
                "idx": idx_i,
                "truth": t_str,
                "L": len(parse_unimod_tokens(t_str)),
                "cn3": [cn3_p, cn3_lp, tk in {nk(s) for s in c3 + n3 if s}],
                "nat_all": [all_sorted[0][1][0] if all_sorted else "", all_sorted[0][1][1] if all_sorted else -1e9, tk in all_pool],
                "nat_meet": [meet_sorted[0][1][0] if meet_sorted else "", meet_sorted[0][1][1] if meet_sorted else -1e9, tk in meet_only],
                "top5_all": [a5_p, a5_lp, tk in {nk(s) for s in all5}],
                "top5_meet": [m5_p, m5_lp, tk in {nk(s) for s in meet5}],
                "top6_all": [a6_p, a6_lp, tk in {nk(s) for s in all6}],
                "new_meet_resc": (tk in meet_only) and (tk not in {nk(s) for s in c3 + n3 if s}),
            })

        done_c = min(s0 + args.batch_size, len(idxs))
        if done_c == len(idxs) or (s0 // args.batch_size + 1) % 10 == 0:
            dt = time.time() - t0
            print(f"  [OFM-3x3] {done_c}/{len(idxs)} ({dt:.1f}s, {done_c/dt:.2f} spec/s, peak={torch.cuda.max_memory_allocated()/1048576:.0f}MiB)", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"elapsed_s": time.time() - t0, "records": out_recs}))
    print(f"[OFM-3x3] Saved {args.out_json} ({len(out_recs)} rows, {time.time()-t0:.1f}s)", flush=True)


def merge_and_score(args: argparse.Namespace) -> None:
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})

    recs: Dict[int, Dict[str, Any]] = {}
    tot_t = 0.0
    for sp in args.shards:
        j = json.loads(Path(sp).read_text())
        tot_t += j["elapsed_s"]
        for r in j["records"]:
            recs[int(r["idx"])] = r
    idxs = sorted(recs)

    def load_saved(p):
        d = pq.read_table(p).to_pydict()
        out = {}
        for i, idx in enumerate(d["orig_idx"]):
            bs = [(d[f"beam_{k}"][i] or "", float(d[f"beam_bidir_{k}"][i])) for k in range(5)]
            bs_ne = [(s, sc) for s, sc in bs if s]
            best = max(bs_ne, key=lambda x: x[1]) if bs_ne else ("", -1e9)
            out[int(idx)] = (best[0], best[1], {nk(s) for s, _ in bs_ne})
        return out

    D = load_saved(args.dual_parquet)
    C = load_saved(args.conly_parquet)
    N = load_saved(args.nonly_parquet)

    truths = [recs[i]["truth"] for i in idxs]
    lengths = [recs[i]["L"] for i in idxs]
    preds: Dict[str, List[str]] = {p: [] for p in POOL_NAMES}
    lps: Dict[str, List[float]] = {p: [] for p in POOL_NAMES}
    ors: Dict[str, List[bool]] = {p: [] for p in POOL_NAMES}

    for i in idxs:
        r = recs[i]; tk = nk(r["truth"])
        for pn, mp in [("dual_5", D), ("c_only_5", C), ("n_only_5", N)]:
            p_s, p_lp, p_set = mp[i]
            preds[pn].append(p_s); lps[pn].append(p_lp); ors[pn].append(tk in p_set)
        for pn, key in [
            ("cn_union_3", "cn3"),
            ("ofm_3x3_native_all", "nat_all"),
            ("ofm_3x3_native_meet", "nat_meet"),
            ("ofm_3x3_top5_all", "top5_all"),
            ("ofm_3x3_top5_meet", "top5_meet"),
            ("ofm_3x3_top6_all", "top6_all"),
        ]:
            preds[pn].append(r[key][0]); lps[pn].append(float(r[key][1])); ors[pn].append(bool(r[key][2]))

    res: Dict[str, Any] = {
        "n": len(idxs), "sum_shard_elapsed_s": tot_t,
        "new_interior_rescues_not_in_cn3": int(sum(1 for i in idxs if recs[i]["new_meet_resc"])),
        "pools": {}, "mcnemar": {}, "by_len": {},
    }
    flags: Dict[str, List[bool]] = {}
    print(f"\n=== STRICT EQUAL-BUDGET OFM_3x3_top5 ON BS 10k (n={len(idxs)}, official _novor_match) ===", flush=True)
    for pn in POOL_NAMES:
        m = official_metrics(preds[pn], lps[pn], truths, ors[pn], rs)
        flags[pn] = m.pop("_flags")
        res["pools"][pn] = m
        print(f"  {pn:22s} | pep={m['pep_recall']*100:5.2f}%  aa_p={m['aa_precision']*100:5.2f}%  aa_r={m['aa_recall']*100:5.2f}%  auprc={m['auprc']:.4f}  r5={m['r5']*100:5.2f}%  or={m['oracle']*100:5.2f}%  emp={m['empty']:3d}", flush=True)

    for a, b in [
        ("ofm_3x3_top5_all", "dual_5"),
        ("ofm_3x3_top5_meet", "dual_5"),
        ("ofm_3x3_top5_all", "c_only_5"),
        ("ofm_3x3_top5_all", "n_only_5"),
        ("ofm_3x3_top5_all", "cn_union_3"),
        ("ofm_3x3_top6_all", "cn_union_3"),
        ("ofm_3x3_top5_meet", "cn_union_3"),
    ]:
        w = sum(1 for x, y in zip(flags[a], flags[b]) if x and not y)
        l = sum(1 for x, y in zip(flags[a], flags[b]) if y and not x)
        dp = (res["pools"][a]["pep_recall"] - res["pools"][b]["pep_recall"]) * 100
        pv = mcnemar_p(w, l)
        res["mcnemar"][f"{a}_vs_{b}"] = {"diff_pp": dp, "w": w, "l": l, "p": pv}
        print(f"  McNemar {a:18s} vs {b:12s}: {dp:+5.2f} pp (w={w:3d}, l={l:3d}, p={pv:.3g})", flush=True)

    print(f"  New interior rescues NOT in true cn_union_3: {res['new_interior_rescues_not_in_cn3']}", flush=True)
    for lb, lo, hi in [("le10", 0, 10), ("11_15", 11, 15), ("16_20", 16, 20), ("gt20", 21, 999)]:
        sel = [j for j, L in enumerate(lengths) if lo <= L <= hi]
        res["by_len"][lb] = {
            "n": len(sel),
            "dual_5": float(np.mean([flags["dual_5"][j] for j in sel])),
            "c_only_5": float(np.mean([flags["c_only_5"][j] for j in sel])),
            "cn_union_3": float(np.mean([flags["cn_union_3"][j] for j in sel])),
            "ofm_3x3_top5_all": float(np.mean([flags["ofm_3x3_top5_all"][j] for j in sel])),
            "or_cn3": float(np.mean([ors["cn_union_3"][j] for j in sel])),
            "or_ofm_full": float(np.mean([ors["ofm_3x3_native_all"][j] for j in sel])),
        }
        b = res["by_len"][lb]
        print(f"  {lb:5s} (n={b['n']:4d}) | d5={b['dual_5']*100:5.2f}%  c5={b['c_only_5']*100:5.2f}%  cn3={b['cn_union_3']*100:5.2f}%  OFM3x3_top5={b['ofm_3x3_top5_all']*100:5.2f}% | or_cn3={b['or_cn3']*100:5.2f}%  or_ofm={b['or_ofm_full']*100:5.2f}% (+{(b['or_ofm_full']-b['or_cn3'])*100:.2f}pp)", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"[OFM-3x3] Merged -> {args.out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shard", "merge"], required=True)
    ap.add_argument("--species", default="bacillus_subtilis")
    ap.add_argument("--input_parquet", default=str(ROOT / "InstaNovo-PepPr/data/nine_species/nine_locked_10k.parquet"))
    ap.add_argument("--ckpt", default=str(ROOT / "hcfm_fm_study/checkpoints/sym_dual_spec_1dec_v2phys_np200_fp16_full/model_best_ema.ckpt"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10000)
    ap.add_argument("--beam_size", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--shards", nargs="*", default=[])
    ap.add_argument("--dual_parquet", default=str(ROOT / "hcfm_fm_study/results/sym1dec_v2phys_np200_fp16_full/bacillus_subtilis_preds.parquet"))
    ap.add_argument("--conly_parquet", default=str(ROOT / "hcfm_fm_study/results/v2phys_ortho_np200/bs_conly.parquet"))
    ap.add_argument("--nonly_parquet", default=str(ROOT / "hcfm_fm_study/results/v2phys_ortho_np200/bs_nonly.parquet"))
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()
    if args.mode == "shard":
        run_shard(args)
    else:
        merge_and_score(args)


if __name__ == "__main__":
    main()
