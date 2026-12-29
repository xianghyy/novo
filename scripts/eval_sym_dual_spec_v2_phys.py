"""Evaluation for SymDualSpec (1-Dec shared vs 2-Dec dual) on HCFM 20k and Nine-Species."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
from eval_dual_stream_v5 import norm_seq, score_files
from instanovo.inference.knapsack import Knapsack
from instanovo.utils.residues import ResidueSet
from instanovo_fm.downstream.de_novo_sequencing.data import DownstreamDeNovoDataProcessor
from sym_dual_spec_v2_phys_model import SymDualSpecV2Phys


@torch.no_grad()
def decode_shard(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    fm_meta = torch.load(ROOT / "weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False)
    rs = ResidueSet(residue_masses=fm_meta["residues"], residue_remapping={"I": "L"})

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cargs = ckpt.get("args", {})
    dec_mode = ckpt.get("decoder_mode") or cargs.get("decoder_mode", "shared")
    model = SymDualSpecV2Phys(
        residue_set=rs,
        fm_ckpt=None,
        decoder_mode=dec_mode,
        use_nar=(not bool(cargs.get("no_nar", False))),
        use_phys_refiner=(not bool(cargs.get("no_phys_refiner", False))),
        use_coord=(not bool(cargs.get("no_coord", False))),
        use_phys_kernel=(not bool(cargs.get("no_phys_kernel", False))),
    ).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    if args.disable_phys_kernel:
        model.use_phys_kernel = False
    print(
        f"[EVAL] Loaded SymDualSpecV2Phys[{dec_mode}] from {args.ckpt} (step={ckpt.get('step')}, "
        f"nar={model.use_nar}, phys_ref={model.use_phys_refiner}, coord={model.use_coord}, "
        f"phys_kern={model.use_phys_kernel}, branch={args.branch_mode})",
        flush=True,
    )

    kn = Knapsack.from_file(str(ROOT / "knapsack_fm_v0.1.0"))
    dec = DualStreamKnapsackBeamSearchDecoder(model, kn)

    proc = DownstreamDeNovoDataProcessor(
        residue_set=rs,
        n_peaks=args.n_peaks,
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
            branch_mode=args.branch_mode,
        )
        B = sp.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
            pure_n = [sn_grid[bi][k] if bs[k] else -1e9 for k in range(5)]
            best_bidir = max(range(5), key=lambda k: bidir[k])
            best_purec = max(range(5), key=lambda k: pure_c[k])
            best_puren = max(range(5), key=lambda k: pure_n[k])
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
                "pred_puren": bs[best_puren],
                "lp_puren": pure_n[best_puren],
            }
            for k in range(5):
                rec[f"beam_{k}"] = bs[k]
                rec[f"beam_lp_{k}"] = blps[k]
                rec[f"beam_bidir_{k}"] = bidir[k]
                rec[f"beam_purec_{k}"] = pure_c[k]
                rec[f"beam_puren_{k}"] = pure_n[k]
            rows_out.append(rec)
            ptr += 1

        if (b_idx + 1) % 30 == 0 or ptr == len(indices):
            dt = time.time() - t0
            print(f"[{args.tag}] {ptr}/{len(indices)} ({ptr/max(dt,1e-6):.2f} spec/s)", flush=True)

    Path(args.out_parquet).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows_out), args.out_parquet)
    print(f"[{args.tag}] Saved {args.out_parquet} ({len(rows_out)} rows)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["decode", "score"], required=True)
    ap.add_argument("--dataset", choices=["hcfm", "nine"], default="hcfm")
    ap.add_argument("--input_parquet", default=str(ROOT / "hcfm_fm_study/data/hcfm_pept811_test_20k.parquet"))
    ap.add_argument("--species", default="bacillus_subtilis")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--tag", default="sym")
    ap.add_argument("--out_parquet", default=None)
    ap.add_argument("--score_files", nargs="+", default=None)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--n_peaks", type=int, default=400)
    ap.add_argument("--branch_mode", default="best_end_per_beam", choices=["best_end_per_beam", "c_only", "n_only", "alt", "joint"])
    ap.add_argument("--disable_phys_kernel", action="store_true")
    args = ap.parse_args()

    if args.mode == "decode":
        decode_shard(args)
    else:
        score_files(args.score_files, args.out_json)


if __name__ == "__main__":
    main()
