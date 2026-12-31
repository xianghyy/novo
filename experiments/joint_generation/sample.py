"""Sample across MassIVE-KB train shards. Reject any nine-10k or selected HCval backbone."""

from shared import *
import argparse


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--count", type=int, default=16384)
    args = a.parse_args()
    rng = random.Random(83175)
    paths = sorted(glob.glob("data/massivekb_official_np200_f32/train/*.parquet"))
    rng.shuffle(paths)
    cols = [
        "sequence",
        "precursor_mz",
        "precursor_charge",
        "mz_array",
        "intensity_array",
    ]
    ban = set(
        backbone(norm_seq(x))
        for x in pq.read_table(
            "../InstaNovo-PepPr/data/nine_species/nine_locked_10k.parquet",
            columns=["sequence"],
        )["sequence"].to_pylist()
    )
    for split in ("dev", "confirm"):
        ban.update(backbone(x) for x in read_data(split)["seq"])
    print("excluded evaluation backbones", len(ban))
    t = time.time()
    rows = []
    seen = set()
    cap = 192
    for file in paths:
        pf = pq.ParquetFile(file)
        grp = rng.randrange(pf.num_row_groups)
        r = pf.read_row_group(grp, columns=cols)
        pool = rng.sample(range(len(r)), min(len(r), 3000))
        sel = []
        for idx in pool:
            s = r["sequence"][idx].as_py()
            k = backbone(s)
            if k in ban or k in seen or not 6 <= len(k) <= 30:
                continue
            if not 1 <= r["precursor_charge"][idx].as_py() <= 6:
                continue
            try:
                ids = encode(s)
            except (KeyError, ValueError, AssertionError):
                continue
            if len(ids) > 30 or len(ids) < 6 or min(ids) < 3:
                continue
            if len(r["mz_array"][idx].as_py()) < 5:
                continue
            seen.add(k)
            sel.append(idx)
            if len(sel) == cap:
                break
        for i, row in zip(sel, r.take(sel).to_pylist()):
            row["idx"] = (Path(file).name, grp, i)
            row["species"] = "mkb"
            rows.append(row)
        if len(rows) % 3072 == 0:
            print("read", len(rows), round(time.time() - t, 2))
        if len(rows) >= args.count:
            break
    assert len(rows) >= args.count
    rng.shuffle(rows)
    rows = rows[: args.count]
    print(
        "picked",
        len(rows),
        "files",
        len(set(x["idx"][0] for x in rows)),
        "KR",
        sum(r["sequence"][-1] in "KR" for r in rows),
    )
    ds = make(rows)
    assert not ban.intersection(backbone(s) for s in ds["seq"])
    assert torch.isfinite(ds["sp"]).all() and torch.isfinite(ds["pr"]).all()
    torch.save(ds, OUT / "mini.pt")
    print("seconds", round(time.time() - t, 2))


if __name__ == "__main__":
    main()
