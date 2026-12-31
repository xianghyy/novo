"""Audit sequence overlap only. No training or scoring."""

from shared import *
from collections import Counter


def pool(k):
    values = set()
    files = sorted(
        glob.glob(
            "../data/test/hcfm_human_peptide811/train-*.parquet"
            if k == "HC"
            else "data/massivekb_official_np200_f32/train/*.parquet"
        )
    )
    n = 0
    for f in files:
        col = pq.read_table(f, columns=["sequence"])["sequence"]
        n += len(col)
        values.update(backbone(s) for s in col.unique().to_pylist())
    print(k, len(files), n, len(values))
    return values


h = pool("HC")
m = pool("MKB")
for s in ("dev", "confirm"):
    d = read_data(s)
    groups = [(backbone(x) in h, backbone(x) in m) for x in d["seq"]]
    for group in ["nine", "hcval"]:
        pick = [
            i
            for i, z in enumerate(d["species"])
            if (group == "hcval") == (z == "hcval")
        ]
        print(
            s,
            group,
            "n",
            len(pick),
            "C-terminal KR",
            sum(d["seq"][i][-1] in "KR" for i in pick),
            "HC/MKB",
            Counter(groups[i] for i in pick),
        )
    torch.save(groups, OUT / ("overlap_" + s + ".pt"))
