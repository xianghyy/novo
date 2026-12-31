"""Shared setup. Run in InstaNovo/hcfm_fm_study, using the instanovo environment."""

import sys, os, glob, random, time, re, json
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from eval_ofm_full import (
    ResidueSet,
    SymDualSpecV2Phys,
    DownstreamDeNovoDataProcessor,
    parse_unimod_tokens,
    norm_seq,
    H2O_MASS,
    CARBON_MASS_DELTA,
    Metrics,
    Knapsack,
    DualStreamKnapsackBeamSearchDecoder,
)
from sym_dual_spec_v1fix_model import SymDualSpec

OUT = Path("results/joint_generation_01")
OUT.mkdir(exist_ok=True, parents=True)
D = "cuda" if torch.cuda.is_available() else "cpu"
if D == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.18)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
torch.set_num_threads(5)
torch.manual_seed(822)
np.random.seed(822)
rs = ResidueSet(
    residue_masses=torch.load(
        "../weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False
    )["residues"],
    residue_remapping={"I": "L"},
)
proc = DownstreamDeNovoDataProcessor(
    residue_set=rs,
    n_peaks=200,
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


def encode(s):
    return list(rs.encode(parse_unimod_tokens(s)))


def backbone(s):
    return re.sub(r"\[.*?\]|-", "", s).replace("I", "L")


def asstr(x):
    return "".join(rs.index_to_residue[int(i)] for i in x)


def model(tag):
    name = {
        "hc2": "v2phys_np200_fp16_full/model_best_ema",
        "hc1": "v1fix_np200_fp16_full/model_best_ema",
        "mk1": "v1fix_mkb_np200_250k/model_ema_step180000",
    }[tag]
    f = "checkpoints/sym_dual_spec_1dec_" + name + ".ckpt"
    ck = torch.load(f, map_location="cpu", weights_only=False)
    m = (SymDualSpecV2Phys if tag == "hc2" else SymDualSpec)(
        residue_set=rs, use_bf16=False
    ).eval()
    m.load_state_dict(ck["model"], strict=True)
    print("source", f, ck["step"], ck["args"]["n_peaks"], "dev", D, flush=True)
    m.use_coord = False
    return m.to(D)


def select(sets=("dev", "confirm")):
    cols = [
        "sequence",
        "precursor_mz",
        "precursor_charge",
        "mz_array",
        "intensity_array",
    ]
    root = "../data/test/hcfm_human_peptide811/"
    table = pq.read_table(
        "../InstaNovo-PepPr/data/nine_species/nine_locked_10k.parquet",
        columns=["species"] + cols,
    )
    val = pq.read_table(root + "val-00000.parquet", columns=cols)
    sp = table["species"].to_numpy()
    out = {s: [] for s in sets}
    rng = random.Random(60231)
    for species in ["hcval"] + sorted(set(sp)):
        isval = species == "hcval"
        tab = val if isval else table
        ids = (
            list(range(30000, len(tab)))
            if isval
            else np.where(sp == species)[0].tolist()
        )
        cut = 384 if isval else 96
        extent = cut + (512 if isval else 192)
        rng.shuffle(ids)
        labs = tab["sequence"].to_pylist()
        seen = set()
        sel = []
        for i in ids:
            st = norm_seq(labs[i]) if not isval else labs[i]
            key = backbone(st)
            if key in seen:
                continue
            seen.add(key)
            sel.append(i)
            if len(sel) == extent:
                break
        assert len(sel) == extent
        for k, indices in [("dev", sel[:cut]), ("confirm", sel[cut:])]:
            if k not in sets:
                continue
            for idx, r in zip(indices, tab.take(indices).to_pylist()):
                r["species"] = species
                r["idx"] = idx
                if not isval:
                    r["sequence"] = norm_seq(r["sequence"])
                out[k].append(r)
    return out


def make(rows):
    sp = []
    pr = []
    for st in range(0, len(rows), 64):
        chunk = rows[st : st + 64]
        batch = proc.collate_fn(
            [
                proc.process_row(
                    {
                        k: r[k]
                        for k in [
                            "precursor_mz",
                            "precursor_charge",
                            "mz_array",
                            "intensity_array",
                        ]
                    }
                )
                for r in chunk
            ]
        )
        x = batch["spectra"]
        sp.append(F.pad(x, (0, 0, 0, 200 - x.shape[1])))
        pr.append(batch["precursors"])
    seq = [r["sequence"] for r in rows]
    p = torch.cat(pr)
    p[:, 1].clamp_(1, 10)
    return dict(
        sp=torch.cat(sp),
        pr=p,
        seq=seq,
        y=[encode(s) for s in seq],
        species=[r["species"] for r in rows],
        idx=[r["idx"] for r in rows],
    )


def read_data(split):
    return torch.load(OUT / (split + ".pt"), map_location="cpu", weights_only=False)


def knap(m):
    return DualStreamKnapsackBeamSearchDecoder(
        m, Knapsack.from_file("../knapsack_fm_v0.1.0")
    )


@torch.no_grad()
def extract(m, ds, batch_size=32):
    rec = []
    t = time.time()
    for i in range(0, len(ds["y"]), batch_size):
        ids = slice(i, i + batch_size)
        sp = ds["sp"][ids].to(D)
        pr = ds["pr"][ids].to(D)
        ys = ds["y"][ids]
        mem = m.encode_memories(sp, pr, None)
        hs = []
        masses = []
        for d in ["c", "n"]:
            seq = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(y if d == "n" else y[::-1]) for y in ys], batch_first=True
            ).to(D)
            h = m.forward_stream_states(
                d,
                mem["x_" + d + "_mem"],
                mem["x_mask"],
                mem["h_nar"],
                mem["nar_mask"],
                seq,
                pr,
                add_bos=True,
            )
            hs.append(h)
            masses.append(F.pad(m.res_masses[seq].cumsum(1), (1, 0)))
        dm = (pr[:, 0:1] - H2O_MASS - sum(masses)).clamp_min(0.0)
        lc, ln = m._run_meeting(*hs, dm, *masses, pr, mem)
        logits = torch.stack((lc, ln), 1).cpu()
        raw = torch.stack((m.c_head(hs[0]), m.n_head(hs[1])), 1).cpu()
        assert torch.isfinite(logits).all()
        for j, y in enumerate(ys):
            rec.append((logits[j, :, : len(y)].clone(), raw[j, :, : len(y)].clone()))
        if (i + batch_size) % (batch_size * 32) == 0:
            print("extracted", i + batch_size, round(time.time() - t, 1), flush=True)
    return rec


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["dev"])
    ap.add_argument("--models", nargs="+", default=["hc2", "mk1", "hc1"])
    a = ap.parse_args()
    print("vocab", rs.vocab)
    for split, rows in select(a.sets).items():
        ds = make(rows)
        torch.save(ds, OUT / (split + ".pt"))
        print(split, len(rows), "max length", max(map(len, ds["y"])))
    del rows
    for name in a.models:
        m = model(name)
        for k in a.sets:
            d = read_data(k)
            t = time.time()
            cache = extract(m, d)
            torch.save(cache, OUT / (name + "_" + k + ".pt"))
            print(
                name,
                k,
                "seconds",
                round(time.time() - t, 1),
                "GB",
                (
                    round(torch.cuda.max_memory_allocated() / 1.0e9, 2)
                    if D == "cuda"
                    else 0
                ),
            )
        del m
