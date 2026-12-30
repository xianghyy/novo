"""Read only. CPU-only experiment. CPU checks, run with python -B in InstaNovo/hcfm_fm_study.
Requires the project environment and local prediction files. Does not train or change model files.
"""

import os, json, glob

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="1",
    HF_HUB_OFFLINE="1",
)


def read(filename):
    with open(filename, encoding="utf-8") as src:
        return json.load(src)


import sys, random

sys.path.insert(0, os.path.abspath("../novo/scripts"))
import time, torch, numpy as np
import torch.nn.functional as F
import pyarrow.parquet as pq
from eval_ofm_full import (
    ResidueSet,
    SymDualSpecV2Phys,
    DownstreamDeNovoDataProcessor,
    parse_unimod_tokens,
    norm_seq,
    H2O_MASS,
)

torch.set_grad_enabled(False)
torch.set_num_threads(2)
rs = ResidueSet(
    residue_masses=torch.load(
        "../weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False
    )["residues"],
    residue_remapping={"I": "L"},
)

from eval_ofm_full import Metrics, CARBON_MASS_DELTA
from collections import Counter
from functools import lru_cache

metric = Metrics(rs)


@lru_cache(60000)
def tok(s):
    return parse_unimod_tokens(s)


@lru_cache(100000)
def ok(g, p):
    a, b = tok(g), tok(p)
    return bool(b) and len(a) == len(b) and metric._novor_match(a, b) == len(a)


def err(s, obs):
    return obs - (H2O_MASS + sum(rs.get_mass(t) for t in tok(s) if t != "-"))


rules = [
    "mean",
    "c",
    "n_side",
    "min",
    "max",
    "mean_len",
    "plus_path",
    "mono_prior",
    "tight_prior",
    "zero_preferred",
]


def process(files):
    counts = Counter()
    for file in files:
        data = pq.read_table(file).to_pydict()
        for i, t in enumerate(data["truth"]):
            counts["n"] += 1
            obs = (float(data["precursor_mz"][i]) - 1.00727646688) * int(
                data["charge"][i]
            )
            e = err(t, obs)
            counts["truth_0"] += int(abs(e) < obs * 5e-5)
            counts["truth_1"] += int(abs(e - CARBON_MASS_DELTA) < obs * 5e-5)
            counts["truth_1ppm"] += int(abs(e) < obs * 1e-6)
            counts["truth_exact"] += int(abs(e) < 1.0e-4)
            cand = []
            for j in range(5):
                s = data[f"beam_{j}"][i]
                if not s:
                    continue
                c, n, ar, gen = [
                    data[f"beam_{k}_{j}"][i] for k in ("purec", "puren", "bidir", "lp")
                ]
                assert abs(ar - 0.5 * (c + n)) < 0.001
                de = abs(err(s, obs))
                cand.append(
                    (
                        [
                            ar,
                            c,
                            n,
                            min(c, n),
                            max(c, n),
                            ar / max(1, len(tok(s))),
                            ar + 0.5 * gen,
                            ar - 1.1 * (de > obs * 5e-5),
                            ar - 1.1 * (de > obs * 1e-5),
                            ar - 10000 * (de > obs * 5e-5),
                        ],
                        ok(t, s),
                        s,
                    )
                )
            if not cand:
                continue
            base = max(cand, key=lambda row: row[0][0])[1]
            assert base == ok(t, data["pred_bidir"][i])
            counts["any"] += any(r[1] for r in cand)
            for k, rule in enumerate(rules):
                a = max(cand, key=lambda row: row[0][k])[1]
                counts[rule] += a
                counts[rule + "_win"] += a and not base
                counts[rule + "_loss"] += base and not a
    return counts


def report(name, z):
    print(
        name,
        [z[k] for k in ["n", "truth_0", "truth_1", "truth_1ppm", "truth_exact", "any"]],
        [[k, z[k], z[k + "_win"], z[k + "_loss"]] for k in rules],
    )


folder = "results/sym1dec_v2phys_np200_fp16_full/"
all9 = Counter()
for p in sorted(glob.glob(folder + "*_preds.parquet")):
    z = process([p])
    report(os.path.basename(p), z)
    all9.update(z)
report("Nine", all9)
report("HCFM", process(sorted(glob.glob(folder + "hcfm_s*.parquet"))))
