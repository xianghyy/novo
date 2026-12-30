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


from pathlib import Path


def read_json(f):
    with open(f) as h:
        return json.load(h)


folder = Path("results")
dset = pq.read_table(
    folder / "sym1dec_v2phys_np200_fp16_full/bacillus_subtilis_preds.parquet"
).to_pylist()
rows = {x["orig_idx"]: x for x in dset}
records = [
    r for j in [0, 1] for r in read_json(folder / f"ofm_3x3_top5/s{j}.json")["records"]
]
assert len(records) == len(rows) == len({r["idx"] for r in records}) == 10000
C = Counter()
groups = {}


def choose(candidates, mode):
    def score(row):
        s, lp = row[:2]
        if not s:
            return -1e20
        pp = abs(err(s, obs)) * 1e6 / obs
        if mode == "mass":
            return lp - 1.1 * (pp > 10)
        if mode == "zero":
            return lp - 10000 * (pp > 50)
        return lp

    return max(candidates, key=score)[0]


for r in records:
    i = r["idx"]
    d = rows[i]
    assert d["truth"] == r["truth"]
    obs = (float(d["precursor_mz"]) - 1.00727646688) * int(d["charge"])
    tt = r["truth"]
    g = tuple(rs.encode(rs.tokenize(tt)))
    ends = [r["cn3"], r["top5_all"]]
    dual = [(d[f"beam_{k}"], d[f"beam_bidir_{k}"]) for k in range(5)]
    assert choose(dual, "plain") == d["pred_bidir"]
    for s, lp in dual:
        if s and s == ends[1][0]:
            C["same_sequence"] += 1
            C["different_lp_over_0.1"] += int(abs(ends[1][1] - lp) > 0.1)
    cand = {
        "dual": dual,
        "cn3": [ends[0]],
        "ofm": [ends[1]],
        "ofm_cn3": ends,
        "ofm_dual": [ends[1]] + dual,
        "both_dual": ends + dual,
    }
    base = ok(tt, ends[1][0])
    for k, x in cand.items():
        for mode in ["plain", "mass", "zero"]:
            s = choose(x, mode)
            a = ok(tt, s)
            C[k, mode, "hit"] += a
            C[k, mode, "win"] += a and not base
            C[k, mode, "loss"] += base and not a
            C[k, mode, "empty"] += not s
            if k == "ofm_dual":
                groups.setdefault(g, Counter())[mode] += int(a) - int(base)
    C["ofm_unique"] += base and not ok(tt, d["pred_bidir"])
    C["dual_unique"] += not base and ok(tt, d["pred_bidir"])
print(
    "unique wins ofm/dual",
    C["ofm_unique"],
    C["dual_unique"],
    "lp differences",
    C["different_lp_over_0.1"],
    "of",
    C["same_sequence"],
    "unique peptide groups",
    len(groups),
)
for k in cand:
    for mode in ["plain", "mass", "zero"]:
        print(k, mode, [C[k, mode, z] for z in ["hit", "win", "loss", "empty"]])
for mode in ["plain", "mass", "zero"]:
    v = np.array([a[mode] for a in groups.values()])
    print("peptide groups wins losses", mode, int((v > 0).sum()), int((v < 0).sum()))
