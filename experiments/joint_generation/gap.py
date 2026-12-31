"""Counterfactual repairs on exact paths, never used by inference."""

from policy import *
from audit import get


def cuts(ds, i):
    seq = ds["y"][i]
    prefix = np.cumsum(R[seq])[:-1]
    mz = ds["sp"][i, :, 0].numpy() * 2500
    mz = mz[mz > 0]
    b = prefix
    y = R[seq].sum() + H2O_MASS - prefix
    z = [1, 2] if int(ds["pr"][i, 1]) > 1 else [1]
    ions = np.stack([a / k + 1.007276 for a in (b, y) for k in z])
    hit = (np.abs(ions[:, :, None] - mz) < 0.02).any((0, 2))
    return [np.r_[hit[::-1], False], np.r_[hit, False]]


def probe(y, p, hit, grid, lp):
    L = len(y)
    tol = p * 5e-5
    count = Counter(all=1)
    if L > 40 or not close(p - H2O_MASS - R[y].sum(), tol):
        return count
    c, n, mask, delta = grid
    loc = np.full((L, L), -1)
    loc[c, n] = np.arange(len(c))
    scores = np.stack(
        [
            np.where(mask & ~TERM, lp[0, c], -np.inf),
            np.where(mask & (~TERM | (n == 0)[:, None]), lp[1, n], -np.inf),
        ],
        1,
    )
    d, r = np.divmod(scores.reshape(len(c), -1).argmax(1), V)
    gt = np.stack([np.array(y[::-1])[c], np.array(y)[n]], 1)

    def walk(u, v):
        while u + v < L:
            k = loc[u, v]
            if close(delta[k], tol) or r[k] != gt[k, d[k]]:
                break
            u += 1 - d[k]
            v += d[k]
        return u, v

    u, v = walk(0, 0)
    if u + v == L:
        count["correct"] += 1
        return count
    k = loc[u, v]
    s = d[k]
    count["first_miss"] += 1
    if u + v + 1 == L:
        count["last"] += 1
        return count
    a = (u, v)[s]
    other = (u, v)[1 - s]
    next_evidence = hit[s][a]
    opposite = hit[1 - s][other]
    label = "hit" if next_evidence else "miss"
    count["own_" + label] += 1
    count["both_missing"] += int(not next_evidence and not opposite)
    count["only_opp"] += int(not next_evidence and opposite)
    chosen = gt[k, s]
    valid = np.isfinite(scores[k, s, chosen])
    second = int(valid and (scores[k, s] > scores[k, s, chosen]).sum() == 1)
    count["rank2_" + label] += second

    def repaired(n_steps):
        return sum(walk(u + n_steps * (1 - s), v + n_steps * s)) == L

    one = repaired(1)
    two = repaired(2)
    count["force_one_" + label] += int(one)
    count["force_one_rank2"] += int(one) * second
    count["force_two_" + label] += int(two)
    if u + v + 2 < L and not next_evidence and hit[s][a + 1]:
        count["missing_then_visible"] += 1
        count["bridge_oracle"] += int(two)
        count["bridge_one_enough"] += int(one)
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="confirm")
    ap.add_argument("--models", nargs="+", default=["hc2", "mk1"])
    args = ap.parse_args()
    ds = read_data(args.split)
    grid = list(collect(ds, Reach()))
    ix = [i for i, s in enumerate(ds["species"]) if s != "hcval"]
    visible = {i: cuts(ds, i) for i in ix}
    for key in args.models:
        cache = get(args.split, key)
        stats = get(args.split, "stat_" + key)
        masks = {
            k: np.array([bool(stats[i][k]) for i in ix]) for k in ("best", "c", "n")
        }
        union = masks["c"] | masks["n"]
        print(
            key,
            "both single",
            int((masks["c"] & masks["n"]).sum()),
            "either",
            int(union.sum()),
            "dual new",
            int((masks["best"] & ~union).sum()),
            "lost",
            int((~masks["best"] & union).sum()),
        )
        count = Counter()
        for i in ix:
            tmp = probe(
                ds["y"][i],
                float(ds["pr"][i, 0]),
                visible[i],
                grid[i],
                cache[i][0].log_softmax(-1).numpy(),
            )
            assert tmp["correct"] == stats[i]["best"]
            count.update(tmp)
        print(key, dict(count))


if __name__ == "__main__":
    main()
