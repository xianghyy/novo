"""Freeze an evaluation panel disjoint by stripped I/L-collapsed peptide.
Run from hcfm_fm_study with the sibling joint_generation on PYTHONPATH.
"""

from shared import *
from collections import Counter
import pyarrow.compute as pc

BASE = Path("results/direct_generation_02")
BASE.mkdir(exist_ok=True)
DEST = BASE / "panel.pt"


def collect(files, normalize=False):
    s = set()
    rows = 0
    for p in files:
        c = pq.read_table(p, columns=["sequence"])["sequence"]
        rows += len(c)
        s.update(
            backbone(norm_seq(x) if normalize else x)
            for x in c.unique().to_pylist()
            if x
        )
    print("read", len(files), "files", rows, "spectra", len(s), "backbones")
    return s


if __name__ == "__main__":
    assert not DEST.exists()
    # Avoid overlap with training, previous benchmark panels and old calibration data.
    ban = collect(
        sorted(glob.glob("data/massivekb_official_np200_f32/train/*.parquet"))
    )
    ban.update(
        collect(sorted(glob.glob("../data/test/hcfm_human_peptide811/train-*.parquet")))
    )
    ban.update(
        collect(["../InstaNovo-PepPr/data/nine_species/nine_locked_10k.parquet"], True)
    )
    ban.update(
        collect(
            [
                "data/hcfm_pept811_test_20k.parquet",
                "../data/test/hcfm_human_peptide811/val-00000.parquet",
                "data/massivekb_official_np200_f32/val_shuffled_100k.parquet",
                "data/massivekb_official_np200_f32/test_20k.parquet",
            ]
        )
    )
    for tag in ("dev", "confirm", "mini"):
        ban.update(backbone(x) for x in read_data(tag)["seq"])
    print("banned", len(ban))
    rng = np.random.default_rng(39017)
    locs = sorted(Path("data/nine_v1_v2_np200_f32/v2").glob("*.parquet"))
    assert len(locs) == 9
    hc = Path("../data/test/hcfm_human_peptide811/test-00000.parquet")
    cols = [
        "sequence",
        "precursor_mz",
        "precursor_charge",
        "mz_array",
        "intensity_array",
    ]
    pools = {}
    seen = set()
    for file in locs + [hc]:
        s = file.stem if file != hc else "HC"
        t = pq.read_table(file, columns=cols[:3])
        ch = t["precursor_charge"].to_numpy()
        mz = t["precursor_mz"].to_numpy()
        vals = t["sequence"].to_pylist()
        # One uniformly shuffled eligible spectrum per backbone. No mass-error or quality filter.
        lens = []
        chosen = []
        skipped = Counter()
        target = 512 if s == "HC" else 256
        for i in rng.permutation(len(vals)):
            seq = vals[i]
            if not seq or not (1 <= ch[i] <= 10 and np.isfinite(mz[i]) and mz[i] > 0):
                skipped["missing_input"] += 1
                continue
            key = backbone(seq)
            if key in ban or key in seen:
                skipped["overlap"] += 1
                continue
            try:
                y = encode(seq)
            except (KeyError, ValueError):
                skipped["vocab"] += 1
                continue
            if (
                asstr(y).replace("I", "L") != seq.replace("-", "").replace("I", "L")
                or not 1 <= len(y) <= 40
                or min(y) < 3
            ):
                skipped["vocab_length"] += 1
                continue
            seen.add(key)
            chosen.append(int(i))
            lens.append(len(y))
            if len(chosen) >= target:
                break
        # Only load row groups with sampled rows.
        pf = pq.ParquetFile(file)
        rr = {}
        start = 0
        for g in range(pf.num_row_groups):
            stop = start + pf.metadata.row_group(g).num_rows
            sub = [j for j in chosen if start <= j < stop]
            if sub:
                batch = (
                    pf.read_row_group(g, columns=cols)
                    .take([j - start for j in sub])
                    .to_pylist()
                )
                for idx, row in zip(sub, batch):
                    row.update(idx=idx, species=s)
                    rr[idx] = row
            start = stop
        pools[s] = [rr[j] for j in chosen]
        print(
            s,
            len(chosen),
            "mean length",
            round(float(np.mean(lens)), 2),
            "filtered among visited",
            dict(skipped),
        )
    common = min(len(v) for k, v in pools.items() if k != "HC")
    assert common > 0
    rows = [x for k, v in pools.items() for x in v[: common if k != "HC" else 512]]
    keys = {backbone(r["sequence"]) for r in rows}
    assert len(keys) == len(rows) and not keys.intersection(ban)
    ds = make(rows)
    print(
        "n",
        len(keys),
        "duplicates",
        len(rows) - len(keys),
        "supervised overlap",
        len(ban & keys),
        "nonpositive inputs",
        int((ds["pr"][:, 0] <= 0).sum()),
        "finite spectra",
        bool(torch.isfinite(ds["sp"]).all()),
    )
    torch.save(ds, DEST)
