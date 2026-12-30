"""Read only. CPU-only experiment. CPU checks, run with python -B in InstaNovo/hcfm_fm_study.
Requires the project environment and local prediction files. Does not train or change model files.
"""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="1",
    HF_HUB_OFFLINE="1",
)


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
torch.set_num_threads(5)
rs = ResidueSet(
    residue_masses=torch.load(
        "../weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False
    )["residues"],
    residue_remapping={"I": "L"},
)
m = SymDualSpecV2Phys(residue_set=rs, use_bf16=False).eval()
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

from eval_ofm_full import Metrics


def load_ema(step):
    path = f"checkpoints/sym_dual_spec_1dec_v2phys_np200_fp16_full/model_ema_step{step}.ckpt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["step"] == step and not ck["args"]["no_coord"]
    m.load_state_dict(ck["model"], strict=True)


def batch(rows):
    ba = proc.collate_fn([proc.process_row(dict(r)) for r in rows])
    pr = ba["precursors"]
    pr[:, 1].clamp_(1.0, 10.0)
    return (
        ba["spectra"],
        pr,
        [list(rs.encode(parse_unimod_tokens(r["sequence"]))) for r in rows],
    )


def prepare(xs):
    return torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x, dtype=torch.long) for x in xs], batch_first=True
    )


from eval_ofm_full import (
    DualStreamKnapsackBeamSearchDecoder,
    Knapsack,
    CARBON_MASS_DELTA,
)
from collections import Counter

load_ema(18000)


def data(name, N, seed):
    if name == "val":
        tab = pq.read_table(
            "../data/test/hcfm_human_peptide811/val-00000.parquet",
            columns=[
                "sequence",
                "mz_array",
                "intensity_array",
                "precursor_mz",
                "precursor_charge",
            ],
        )
        # Skip rows used by the first 240 batches during checkpoint selection.
        ids = random.Random(seed).sample(range(20000, len(tab)), N)
    else:
        tab = pq.read_table(
            "../InstaNovo-PepPr/data/nine_species/nine_locked_10k.parquet",
            filters=[("species", "=", name)],
        )
        excluded = set(random.Random(417).sample(range(len(tab)), 192)) | set(
            random.Random(303).sample(range(len(tab)), 768)
        )
        ids = random.Random(seed).sample(
            [j for j in range(1000, len(tab)) if j not in excluded], N
        )
    rows = tab.take(ids).to_pylist()
    if name != "val":
        for row in rows:
            row["sequence"] = norm_seq(row["sequence"])
    return rows


from itertools import groupby
from collections import defaultdict


def local(pep, conf):
    # Each three-token tag can be placed at the mass accumulated from N or C.
    # The weaker requirement "present anywhere" is tracked separately.
    items = []
    for i in range(1, len(pep) - 3):
        t = pep[i : i + 3]
        if any(not rs.index_to_residue[k][0].isalpha() for k in t):
            continue
        items.append((min(conf[i : i + 3]), i, t))
    return items


def test(rows):
    cnt = Counter()
    for st in range(0, len(rows), 24):
        sp, pr, ys = batch(rows[st : st + 24])
        mem = m.encode_memories(sp, pr, None)
        pv, idx = mem["nar_ctc_logits"].softmax(-1).max(-1)
        for v, t, gold in zip(pv.tolist(), idx.tolist(), ys):
            pred = []
            conf = []
            for k, r in groupby(zip(t, v), key=lambda q: q[0]):
                if k == 0:
                    continue
                pred.append(k)
                conf.append(max(s for l, s in r))
            cnt["n"] += 1
            cnt["exact"] += int(pred == gold)
            if pred == gold:
                continue
            cnt["miss"] += 1

            def masses(tk):
                return np.r_[0, np.cumsum([float(m.res_masses[a]) for a in tk])]

            mp, mg = masses(pred), masses(gold)
            # Only use predicted positions and CTC confidence to choose a tag.
            items = sorted(local(pred, conf), key=lambda x: -x[0])
            for tag, cut in [("any", 0.0), ("conf90", 0.9)]:
                if not items or items[0][0] < cut:
                    continue
                confmin, i, triple = items[0]
                ix = [j for j in range(len(gold) - 2) if gold[j : j + 3] == triple]
                left = any(abs(mp[i] - mg[j]) <= 0.02 for j in ix)
                right = any(
                    abs((mp[-1] - mp[i + 3]) - (mg[-1] - mg[j + 3])) <= 0.02 for j in ix
                )
                cnt[tag + "_proposed"] += 1
                cnt[tag + "_present"] += bool(ix)
                cnt[tag + "_n"] += left
                cnt[tag + "_c"] += right
                cnt[tag + "_either"] += left or right
                cnt[tag + "_both"] += left and right
                cnt[tag + "_nearest"] += left if i <= len(pred) - i - 3 else right
    return cnt


print(
    "Seed 6928. Internal CTC tag length 3. Exact IL-normalized comparison, one tag per draft. 0.02 Da flank tolerance."
)
for name in ["bacillus_subtilis", "val"]:
    print(name, dict(test(data(name, 192, 6928))))
