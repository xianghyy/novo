"""2-GPU/Single-GPU Evaluation for CTC-Supervised Gate-Free DualStream v5."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "instanovo-fm" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dual_stream_knapsack_beam_search import DualStreamKnapsackBeamSearchDecoder
from evaluate_all import parse_unimod_tokens
from fm_in12_dual_stream_v5_model import FMIn12DualStreamV5
from instanovo.constants import LEGACY_PTM_TO_UNIMOD
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor


def norm_seq(s: str) -> str:
    for a, b in LEGACY_PTM_TO_UNIMOD.items():
        s = (s or "").replace(a, b)
    return s


def _norm_il(tok: str) -> str:
    return "L" if tok == "I" else tok


@torch.no_grad()
def decode_shard(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cargs = ckpt.get("args", {})
    model = FMIn12DualStreamV5(
        residue_set=rs,
        ar_orig_ckpt=None,
        rank_c=int(cargs.get("rank_c", 32)),
        rank_n=int(cargs.get("rank_n", 96)),
    ).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)

    kn = Knapsack.from_file(str(ROOT / "knapsack_fm_v0.1.0"))
    dec = DualStreamKnapsackBeamSearchDecoder(model, kn)

    proc = DownstreamDeNovoDataProcessor(
        residue_set=rs,
        n_peaks=400,
        min_mz=50.0,
        max_mz=2500.0,
        min_intensity=1e-6,
        remove_precursor_tol=2.0,
        use_spectrum_utils=False,
        normalize_mz=True,
        peak_ordering="sorted",
        annotated=False,
        return_str=False,
        reverse_peptide=True,
        add_eos=False,
    )

    if args.dataset == "hcfm":
        ds = load_dataset("parquet", data_files=args.input_parquet, split="train")
        total_n = len(ds)
        start = args.start if args.start >= 0 else 0
        end = args.end if args.end > 0 else total_n
        ds = ds.select(range(start, end))
        indices = list(range(start, end))
        truths = [ds[i]["sequence"] for i in range(len(ds))]
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=lambda b: proc.collate_fn([proc.process_row(dict(r)) for r in b]),
        )
    else:
        tbl = pq.read_table(args.input_parquet)
        tbl = tbl.filter(pc.equal(tbl["species"], args.species))
        raw = [
            {**r, "orig_idx": idx, "norm_sequence": norm_seq(r["sequence"])}
            for idx, r in enumerate(tbl.to_pylist())
        ]
        indices = [r["orig_idx"] for r in raw]
        truths = [r["norm_sequence"] for r in raw]

        class _DS(torch.utils.data.Dataset):
            def __len__(self):
                return len(raw)

            def __getitem__(self, i):
                r = raw[i]
                return proc.process_row(
                    {
                        "mz_array": r["mz_array"],
                        "intensity_array": r["intensity_array"],
                        "precursor_mz": float(r["precursor_mz"]),
                        "precursor_charge": int(r["precursor_charge"]),
                        "sequence": r["norm_sequence"],
                    }
                )

        loader = DataLoader(_DS(), batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=proc.collate_fn)

    rows_out: List[Dict[str, Any]] = []
    t0 = time.time()
    ptr = 0
    for b_idx, batch in enumerate(loader):
        sp = batch["spectra"].to(device, non_blocking=True)
        pr = batch["precursors"].to(device, non_blocking=True)
        p_safe = pr.clone()
        p_safe[:, 1] = p_safe[:, 1].clamp(1.0, 10.0)
        res = dec.decode(
            sp,
            p_safe,
            beam_size=5,
            max_length=42,
            mass_tolerance=50e-6,
            max_isotope=1,
            return_beam=True,
            branch_mode="best_end_per_beam",
        )
        B = sp.shape[0]
        mem = model.encode_memories(sp, p_safe, None)
        sc_grid, sn_grid = [[] for _ in range(B)], [[] for _ in range(B)]
        for k in range(5):
            sk = [res[f"predictions_beam_{k}"][bi] for bi in range(B)]
            sc_k, sn_k = model.score_pure_directions(sk, p_safe, mem)
            for bi in range(B):
                sc_grid[bi].append(sc_k[bi])
                sn_grid[bi].append(sn_k[bi])

        for bi in range(B):
            bs = [res[f"predictions_beam_{k}"][bi] for k in range(5)]
            blps = [float(res[f"predictions_log_probability_beam_{k}"][bi]) for k in range(5)]
            bidir = [0.5 * (sc_grid[bi][k] + sn_grid[bi][k]) if bs[k] else -1e9 for k in range(5)]
            pure_c = [sc_grid[bi][k] if bs[k] else -1e9 for k in range(5)]
            best_bidir = max(range(5), key=lambda k: bidir[k])
            best_purec = max(range(5), key=lambda k: pure_c[k])
            rec: Dict[str, Any] = {
                "orig_idx": indices[ptr],
                "truth": truths[ptr],
                "charge": int(p_safe[bi, 1].item()),
                "precursor_mz": float(p_safe[bi, 2].item()),
                "pred_beam0": bs[0],
                "lp_beam0": blps[0],
                "pred_bidir": bs[best_bidir],
                "lp_bidir": bidir[best_bidir],
                "pred_purec": bs[best_purec],
                "lp_purec": pure_c[best_purec],
            }
            for k in range(5):
                rec[f"beam_{k}"] = bs[k]
                rec[f"beam_lp_{k}"] = blps[k]
                rec[f"beam_bidir_{k}"] = bidir[k]
            rows_out.append(rec)
            ptr += 1

        if (b_idx + 1) % 30 == 0 or ptr == len(indices):
            dt = time.time() - t0
            print(f"[{args.tag}] {ptr}/{len(indices)} ({ptr/max(dt,1e-6):.2f} spec/s)", flush=True)

    Path(args.out_parquet).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows_out), args.out_parquet)
    print(f"[{args.tag}] Saved {args.out_parquet} ({len(rows_out)} rows)", flush=True)


def score_files(files: List[str], out_json: str) -> None:
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})
    M = Metrics(rs, isotope_error_range=(0, 1))
    rows = []
    for f in files:
        rows.extend(pq.read_table(f).to_pylist())
    rows.sort(key=lambda x: x["orig_idx"])

    truths = [r["truth"] for r in rows]
    t_toks = [parse_unimod_tokens(t) for t in truths]
    summary: Dict[str, Any] = {"n": len(rows)}

    for key, pcol, scol in [
        ("beam0", "pred_beam0", "lp_beam0"),
        ("bidir", "pred_bidir", "lp_bidir"),
        ("purec", "pred_purec", "lp_purec"),
    ]:
        preds = [r[pcol] for r in rows]
        p_toks = [parse_unimod_tokens(p) for p in preds]
        scores = np.array([r[scol] for r in rows], dtype=float)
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
        aa_p, aa_r, _, _ = M.compute_precision_recall(truths, preds)

        n1_ok = sum(1 for tt, pt in zip(t_toks, p_toks) if tt and pt and _norm_il(tt[0]) == _norm_il(pt[0]))
        c1_ok = sum(1 for tt, pt in zip(t_toks, p_toks) if tt and pt and _norm_il(tt[-1]) == _norm_il(pt[-1]))
        nterm_idx = [i for i, tt in enumerate(t_toks) if tt and tt[0].startswith("[")]
        nterm_tok_ok = sum(1 for i in nterm_idx if p_toks[i] and p_toks[i][0] == t_toks[i][0])
        nterm_whole_ok = sum(1 for i in nterm_idx if bool(match[i]))

        len_bins = {"le10": [], "11_15": [], "16_20": [], "gt20": []}
        for i, tt in enumerate(t_toks):
            L = len(tt)
            kl = "le10" if L <= 10 else ("11_15" if L <= 15 else ("16_20" if L <= 20 else "gt20"))
            len_bins[kl].append(bool(match[i]))
        chg_bins: Dict[str, List[bool]] = {}
        for i, r in enumerate(rows):
            c = int(r.get("charge", 2))
            ck = f"{c}+" if c < 4 else "4+ge"
            chg_bins.setdefault(ck, []).append(bool(match[i]))

        summary[key] = {
            "pep_recall": float(match.mean()),
            "aa_precision": float(aa_p),
            "aa_recall": float(aa_r),
            "auprc": auprc,
            "recall_at_5pct_error": rec5,
            "anatomy": {
                "N1_acc": n1_ok / len(rows),
                "C1_acc": c1_ok / len(rows),
                "NtermMod_tok0_ok": nterm_tok_ok,
                "NtermMod_whole_ok": nterm_whole_ok,
                "NtermMod_total": len(nterm_idx),
                "length_recall": {k: {"n": len(v), "recall": float(np.mean(v)) if v else 0.0} for k, v in len_bins.items()},
                "charge_recall": {k: {"n": len(v), "recall": float(np.mean(v)) if v else 0.0} for k, v in sorted(chg_bins.items())},
            },
        }

    ora = sum(
        any((pt := parse_unimod_tokens(r[f"beam_{k}"])) and len(pt) == len(tt) and M._novor_match(tt, pt) == len(tt) for k in range(5))
        for r, tt in zip(rows, t_toks)
    ) / len(rows)
    uniq = sum(len({r[f"beam_{k}"] for k in range(5) if r[f"beam_{k}"]}) for r in rows) / len(rows)
    summary["oracle"] = ora
    summary["avg_unique_beam"] = uniq
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["decode", "score"], required=True)
    ap.add_argument("--dataset", choices=["hcfm", "nine"], default="hcfm")
    ap.add_argument("--input_parquet", default=str(ROOT / "hcfm_fm_study/data/hcfm_pept811_test_20k.parquet"))
    ap.add_argument("--ckpt", required=False, default="")
    ap.add_argument("--species", default="")
    ap.add_argument("--start", type=int, default=-1)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--tag", default="shard")
    ap.add_argument("--out_parquet", default="")
    ap.add_argument("--score_files", nargs="*", default=[])
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()
    if args.mode == "decode":
        decode_shard(args)
    else:
        score_files(args.score_files, args.out_json)


if __name__ == "__main__":
    main()
