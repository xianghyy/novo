"""Paired analysis on fixed all-input denominators; species-stratified bootstrap."""

from panel import *
from metrics_eval import evaluate
from scipy.stats import binomtest
import argparse


def paired(u, v, strata):
    gain = int((u & ~v).sum())
    loss = int((v & ~u).sum())
    # The multinomial construction exactly resamples the three possible paired differences.
    gen = np.random.default_rng(39018)
    draws = np.zeros(10000)
    for name in sorted(set(strata)):
        mask = strata == name
        x, y = u[mask], v[mask]
        counts = [(x & ~y).sum(), (x == y).sum(), (y & ~x).sum()]
        b = gen.multinomial(len(x), np.array(counts) / len(x), len(draws))
        draws += b[:, 0] - b[:, 2]
    return dict(
        gain=gain,
        loss=loss,
        pp=round(100 * (gain - loss) / len(u), 3),
        ci95=np.quantile(draws * (100 / len(u)), [0.025, 0.975]).round(3).tolist(),
        p=float("%.5g" % binomtest(gain, gain + loss).pvalue) if gain + loss else 1.0,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="metrics")
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    data = torch.load(DEST, weights_only=False, map_location="cpu")
    sp = np.array(data["species"])
    assert (sp == "HC").sum() == 512 and len(sp) == 2492
    nine = sp != "HC"
    assert len(set(sp[nine])) == 9 and all(
        (sp == s).sum() == 220 for s in set(sp[nine])
    )
    jobs = [
        "hc2.coord",
        "mk1.best",
        "transfer.c",
        "transfer.n",
        "transfer.best",
        "transfer.beam2",
        "transfer.look2",
    ]
    stats = {}
    runtime = {}
    if a.all:
        jobs += ["transfer.c2", "transfer.n2"]
    for j in jobs:
        d = torch.load(BASE / f"panel.{j}.pt", weights_only=False)
        assert len(d["pred"]) == len(sp)
        stats[j] = evaluate(data, d["pred"])
        # direct.py records counts in the stable mass-sorted processing order.
        # The prediction strings are already restored to dataset order.
        counts = np.array(d["counts"])
        if len(counts):
            ids = np.argsort(data["pr"][:, 0].numpy(), kind="stable")
            ordered = np.empty_like(counts)
            ordered[ids] = counts
            assert np.array_equal(ordered[ids], counts) and len(counts) == len(sp)
            counts = ordered
        stats[j]["counts"] = counts
        runtime[j] = round(d["seconds"], 2)
    result = {}
    pairs = [
        ("transfer.look2", "transfer.beam2"),
        ("transfer.look2", "transfer.best"),
        ("transfer.beam2", "transfer.best"),
        ("transfer.best", "transfer.c"),
        ("transfer.best", "transfer.n"),
        ("transfer.best", "mk1.best"),
        ("transfer.best", "hc2.coord"),
        ("mk1.best", "hc2.coord"),
    ]
    for j in jobs[7:]:
        pairs.append((j, "transfer.beam2" if "beam2" in j else "transfer.best"))
    groups = {"nine": nine, "HCFM": ~nine}
    groups.update({s: sp == s for s in sorted(set(sp[nine]))})
    for group, ix in groups.items():
        sub = {}
        hits = {}
        for j, r in stats.items():
            u = r["pep"][ix]
            hits[j] = u
            entry = dict(
                n=len(u),
                correct=int(u.sum()),
                pep=round(u.mean() * 100, 3),
                empty=int((r["lp"][ix] == 0).sum()),
                exact=int(r["strict"][ix].sum()),
                aa=round(100 * r["aa"][ix].sum() / r["lt"][ix].sum(), 3),
            )
            if len(r["counts"]):
                use = r["counts"][ix]
                entry.update(
                    states=int(use.sum()),
                    per_spectrum=round(float(use.mean()), 3),
                    max_states=int(use.max()),
                )
            sub[j] = entry
            if group in ("nine", "HCFM"):
                print(group, j, entry)
        both = {}
        for tag in ["transfer.best", "transfer.beam2", "transfer.look2"]:
            union = hits["transfer.n"] | hits["transfer.c"]
            both[tag] = dict(
                intersection=int((hits["transfer.n"] & hits["transfer.c"]).sum()),
                any_single=int(union.sum()),
                gain_over_union=int((hits[tag] & ~union).sum()),
                missed_among_union=int((~hits[tag] & union).sum()),
            )
        contrasts = {
            u + " minus " + v: paired(hits[u], hits[v], sp[ix]) for u, v in pairs
        }
        if group in ("nine", "HCFM"):
            print(group, contrasts)
            print(group, "descriptive oracle union", both)
        result[group] = dict(metrics=sub, paired=contrasts, complementarity=both)
    result["runtime_seconds"] = runtime
    print(runtime)
    Path(__file__).with_name(a.out + ".json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
