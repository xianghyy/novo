"""Does the descriptive association depend on the definition of a matched cleavage?"""

from panel import *
from policy import *


def main():
    data = torch.load(DEST, map_location="cpu", weights_only=False)
    cache = torch.load(BASE / "transfer_diag.pt", weights_only=False)
    plans = [
        (0.01, 2, False),
        (0.02, 2, False),
        (0.05, 2, False),
        (0.02, 3, False),
        (0.02, 2, True),
    ]
    counts = [Counter() for _ in plans]
    for i, (c, n, mask, rem) in enumerate(collect(data, Reach())):
        if data["species"][i] == "HC":
            continue
        y = data["y"][i]
        length = len(y)
        lp = cache[i][0].log_softmax(-1).numpy()
        valid = np.stack((mask & ~TERM, mask & (~TERM | (n == 0)[:, None])), 1)
        sc = np.where(valid, np.stack((lp[0, c], lp[1, n]), 1), -np.inf)
        d, a = np.divmod(sc.reshape(len(c), -1).argmax(1), V)
        loc = np.zeros((length, length), int)
        loc[c, n] = np.arange(len(c))
        b = R[y].cumsum()[:-1]
        f = R[y].sum() + H2O_MASS - b
        mz = data["sp"][i, :, 0].numpy() * 2500
        mz = mz[mz > 0]
        vis = []
        for tol, max_z, loss in plans:
            z = range(1, min(int(data["pr"][i, 1]), max_z) + 1)
            offsets = [0, H2O_MASS, 17.02655] if loss else [0]
            ions = np.stack(
                [(m - l) / j + 1.007276 for m in (b, f) for j in z for l in offsets]
            )
            vis.append((np.abs(ions[:, :, None] - mz) < tol).any((0, 2)))
        u = v = 0
        for t in range(length - 1):
            k = loc[u, v]
            side = d[k]
            bad = a[k] != y[v if side else -1 - u]
            for counter, hit in zip(counts, vis):
                obs = hit[-1 - u], hit[v]
                key = "seen" if obs[side] else "missing"
                counter["n_" + key] += 1
                counter["errors_" + key] += int(bad)
                counter["both_missing_errors"] += int(bad and not any(obs))
            if bad:
                break
            u += 1 - side
            v += side
    assert counts[1]["errors_missing"] == 549
    out = {str(k): dict(c) for k, c in zip(plans, counts)}
    print(out)
    Path(__file__).with_name("ions.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
