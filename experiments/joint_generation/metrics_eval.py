"""Per-spectrum official metrics and paired differences. No search or candidate scoring."""

from shared import *
from audit import get
import argparse
from scipy.stats import binomtest


def evaluate(ds, pred):
    metric = Metrics(rs, isotope_error_range=(0, 1))
    y = [parse_unimod_tokens(s) for s in ds["seq"]]
    x = [parse_unimod_tokens(s) if s else [] for s in pred]
    n = np.array([metric._novor_match(t, p) if p else 0 for t, p in zip(y, x)])
    lp = np.array(list(map(len, x)))
    lt = np.array(list(map(len, y)))
    ok = (n == lp) & (n == lt) & (lp > 0)
    return dict(
        pep=ok,
        aa=n,
        lt=lt,
        lp=lp,
        strict=np.array([p == asstr(t) for p, t in zip(pred, ds["y"])]),
    )


def paired(a, b):
    win = (a & ~b).sum().item()
    loss = (b & ~a).sum().item()
    p = binomtest(win, win + loss).pvalue if win + loss else 1.0
    # Paired bootstrap for a mean of differences taking values -1, 0, 1
    gen = np.random.default_rng(814)
    dif = np.array([win, len(a) - win - loss, loss]) / len(a)
    samp = gen.multinomial(len(a), dif, 20000)
    lo, hi = np.quantile((samp[:, 0] - samp[:, 2]) * 100 / len(a), [0.025, 0.975])
    return dict(
        gained=win,
        lost=loss,
        delta_pp=round((win - loss) * 100 / len(a), 3),
        ci95=[round(lo, 3), round(hi, 3)],
        p=float(f"{p:.4g}"),
    )


def report(args):
    ds = read_data(args.split)
    ov = get(args.split, "overlap")
    nine = np.array(ds["species"]) != "hcval"
    clean = np.array([not any(q) for q in ov])
    groups = {
        "nine": nine,
        "nine_unseen": nine & clean,
        "hcval": ~nine,
        "hcval_valid": ~nine & (ds["pr"][:, 0].numpy() > 0),
    }
    if args.detail:
        for species in sorted(set(ds["species"]) - {"hcval"}):
            groups[species] = np.array(ds["species"]) == species
    if args.limit:
        subset = np.zeros(len(nine), bool)
        for s in sorted(set(ds["species"]) - {"hcval"}):
            subset[np.flatnonzero(np.array(ds["species"]) == s)[: args.limit]] = True
        groups = {"nine": subset, "nine_unseen": subset & clean}
    results = {}
    stats = {}
    for name in args.jobs:
        suffix = f"_b{args.beam}" + (f"_first{args.limit}" if args.limit else "")
        pred = get(args.split + suffix, name)
        assert len(pred) == len(nine)
        stats[name] = evaluate(ds, pred)
        assert all(np.isfinite(t).all() for t in stats[name].values())
    for group, index in groups.items():
        d = {}
        for name, r in stats.items():
            entry = dict(
                n=int(index.sum()),
                hit=int(r["pep"][index].sum()),
                exact=int(r["strict"][index].sum()),
                pep_recall=round(100 * r["pep"][index].mean(), 3),
                aa_recall=round(100 * r["aa"][index].sum() / r["lt"][index].sum(), 3),
                empty=int((r["lp"][index] == 0).sum()),
            )
            base = name.split(".")[0] + ".best"
            for ref in sorted(set([args.jobs[0], base, "mk1.best", "hc2.coord"])):
                if ref == name or ref not in stats:
                    continue
                entry["vs_" + ref] = paired(r["pep"][index], stats[ref]["pep"][index])
            d[name] = entry
        results[group] = d
        if group in ("nine", "nine_unseen", "hcval"):
            for name, e in d.items():
                print(group, name, e)
    summary = json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True)
    (Path(__file__).resolve().parent / (args.out + ".json")).write_text(summary + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--split", default="confirm")
    ap.add_argument("--out", default="metrics")
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--detail", action="store_true")
    report(ap.parse_args())
