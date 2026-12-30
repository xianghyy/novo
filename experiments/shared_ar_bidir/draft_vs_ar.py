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


from eval_ofm_full import nk

metric = Metrics(rs)


def tagcheck(name, n, seed):
    folder = "results/sym1dec_v2phys_np200_fp16_full/"
    if name == "bacillus_subtilis":
        rows = data(name, n, seed)
        ex = set(random.Random(417).sample(range(10000), 192)) | set(
            random.Random(303).sample(range(10000), 768)
        )
        ids = random.Random(seed).sample(
            [i for i in range(1000, 10000) if i not in ex], n
        )
        paths = [folder + name + "_preds.parquet"]
    else:
        table = pq.read_table("data/hcfm_pept811_test_20k.parquet")
        ids = random.Random(seed).sample(range(len(table)), n)
        rows = table.take(ids).to_pylist()
        paths = [folder + "hcfm_s0.parquet", folder + "hcfm_s1.parquet"]
    saved = {r["orig_idx"]: r for f in paths for r in pq.read_table(f).to_pylist()}
    assert all(
        nk(rows[i]["sequence"]) == nk(saved[idx]["truth"]) for i, idx in enumerate(ids)
    )
    cnt = Counter()
    for st in range(0, n, 24):
        sp, pr, ys = batch(rows[st : st + 24])
        mem = m.encode_memories(sp, pr, None)
        pv, idx = mem["nar_ctc_logits"].softmax(-1).max(-1)
        for z, (v, t, gold) in enumerate(zip(pv.tolist(), idx.tolist(), ys)):
            rec = saved[ids[st + z]]
            pred = []
            conf = []
            for k, r in groupby(zip(t, v), key=lambda q: q[0]):
                if k == 0:
                    continue
                pred.append(k)
                conf.append(max(s for l, s in r))

            def hit(s):
                gt = parse_unimod_tokens(rec["truth"])
                b = parse_unimod_tokens(s or "")
                return (
                    bool(b)
                    and len(gt) == len(b)
                    and metric._novor_match(gt, b) == len(gt)
                )

            def contains(h, p):
                return any(p[i : i + 3] == h for i in range(len(p) - 2))

            cs = [rec[f"beam_{i}"] or "" for i in range(5)]
            ok = hit(rec["pred_bidir"])
            cnt["n"] += 1
            cnt["AR_top1"] += ok
            tags = sorted(local(pred, conf), key=lambda a: -a[0])
            if not tags or tags[0][0] < 0.9:
                continue
            _, _, h = tags[0]
            cnt["tag"] += 1
            cnt["tag_correct"] += contains(h, gold)
            cnt["tag_AR_wrong"] += not ok

            def supported(s):
                return contains(h, list(rs.encode(rs.tokenize(s or ""))))

            if supported(rec["pred_bidir"]):
                continue
            cnt["tag_disagrees"] += 1
            cnt["tag_true_AR_wrong"] += not ok and contains(h, gold)
            cnt["AR_right_tag_absent"] += ok
            matches = [i for i in range(5) if supported(cs[i])]
            if not matches:
                continue
            j = max(matches, key=lambda a: rec[f"beam_bidir_{a}"])
            cnt["alternative"] += 1
            cnt["alternative_win"] += hit(cs[j]) and not ok
            cnt["alternative_loss"] += ok and not hit(cs[j])
    print(name, dict(cnt))


for name in ["bacillus_subtilis", "hcfm20k"]:
    tagcheck(name, 192, 6928)
