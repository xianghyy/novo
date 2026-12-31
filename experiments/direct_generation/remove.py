"""Matched peak removals. One sampled teacher-forced decision per eligible spectrum.
Uses reference positions to construct stress tests; never an inference benchmark.
"""

from panel import *
from adapt import restore
from policy import *
from score import paired


def drop(sp, peaks):
    keep = np.ones(len(sp), bool)
    keep[peaks] = False
    x = torch.zeros_like(sp)
    x[: keep.sum()] = sp[keep]
    x[:, 1] = F.normalize(x[:, 1], dim=0)
    return x


def design(data):
    gen = np.random.default_rng(39019)
    sub = []
    removed = []
    control = []
    states = []
    details = []
    for i, y in enumerate(data["y"]):
        if data["species"][i] == "HC" or len(y) < 5:
            continue
        # Draw a side, then a random feasible split with at least three unknown residues.
        s = gen.integers(2)
        sp = data["sp"][i]
        mz = sp[:, 0].numpy() * 2500
        amp = sp[:, 1].numpy()
        b = np.cumsum(R[y])[:-1]
        yy = R[y].sum() + H2O_MASS - b
        z = [1, 2] if int(data["pr"][i, 1]) > 1 else [1]
        ions = np.stack([x / k + 1.007276 for x in (b, yy) for k in z])
        near = (np.abs(ions[:, :, None] - mz) < 0.02).any(0)
        c, n = np.triu_indices(len(y) - 2)
        n = len(y) - 3 - n
        for j in gen.permutation(len(c)):
            cuts = len(y) - 2 - c[j], n[j]
            direct = near[cuts[s]]
            other = near[cuts[1 - s]]
            target = np.flatnonzero(direct)
            if not len(target) or (direct & other).any():
                continue
            pool = np.flatnonzero((mz > 0) & ~(direct | other))
            if len(pool) < len(target) + 1:
                continue
            matched = []
            for a in target[np.argsort(-amp[target])]:
                k = np.argmin(np.abs(amp[pool] - amp[a]))
                matched.append(pool[k])
                pool = np.delete(pool, k)
            sub.append(i)
            states.append([c[j], n[j], s])
            details.append(
                [
                    len(target),
                    float(amp[target].sum()),
                    float(amp[matched].sum()),
                    bool(other.any()),
                ]
            )
            removed.append(drop(sp, target))
            control.append(drop(sp, matched))
            break
    d = {
        k: (v[sub] if torch.is_tensor(v) else [v[i] for i in sub])
        for k, v in data.items()
    }
    return (
        d,
        np.array(states),
        np.array(details),
        torch.stack(removed),
        torch.stack(control),
    )


def label(ds, st, cache, reach):
    y = ds["y"]
    lens = st[:, :2]
    side = st[:, 2]
    row = np.arange(len(st))
    p = ds["pr"][:, 0].double().numpy()
    rem = (
        p
        - H2O_MASS
        - np.array(
            [R[t[::-1][:u]].sum() + R[t[:v]].sum() for t, (u, v) in zip(y, lens)]
        )
    )
    gt = np.array([[t[-1 - u], t[v]] for t, (u, v) in zip(y, lens)])
    lp = np.stack(
        [r[0].log_softmax(-1).numpy()[[0, 1], uv] for r, uv in zip(cache, lens)]
    )
    d, aa, ok = choose(reach, lp, rem, p, lens, "best")
    correct = []
    for j, name in enumerate(["c", "n"]):
        _, a, q = choose(reach, lp, rem, p, lens, name)
        correct.append(q & (a == gt[:, j]))
    good = np.stack(correct, 1)
    return dict(
        target=good[row, side],
        opposite=good[row, 1 - side],
        dual=ok & (aa == gt[row, d]),
        chose_target=ok & (d == side),
        both_wrong=~good.any(1),
    )


@torch.inference_mode()
def main():
    data = torch.load(DEST, map_location="cpu", weights_only=False)
    ds, st, details, rem, ctrl = design(data)
    reach = Reach()
    m = restore("transfer").eval()
    results = {}
    for name, x in [("natural", ds["sp"]), ("control", ctrl), ("target_removed", rem)]:
        results[name] = label(ds, st, extract(m, dict(ds, sp=x), 48), reach)
    strata = np.array(ds["species"])
    summary = dict(
        n=len(st),
        mean_peaks=float(details[:, 0].mean()),
        target_intensity=float(details[:, 1].mean()),
        control_intensity=float(details[:, 2].mean()),
    )
    for g, ix in [
        ("all", np.ones(len(st), bool)),
        ("other_visible", details[:, 3] > 0),
        ("other_missing", details[:, 3] == 0),
    ]:
        a = dict(n=int(ix.sum()))
        for key in results["natural"]:
            a[key] = {n: int(d[key][ix].sum()) for n, d in results.items()}
            a[key]["effect"] = paired(
                results["target_removed"][key][ix],
                results["control"][key][ix],
                strata[ix],
            )
        summary[g] = a
    print(summary)
    Path(__file__).with_name("removal.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
