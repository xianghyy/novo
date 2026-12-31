"""Causal first-error replay and exact directional oracle. No candidate rescoring."""

from shared import *
from collections import Counter
import argparse

R = np.array(
    [float(rs.get_mass(t)) if t not in rs.special_tokens else 0.0 for t in rs.vocab]
)
SPECIAL = np.array([t in rs.special_tokens for t in rs.vocab])
TERM = np.array([t not in rs.special_tokens and not t[0].isalpha() for t in rs.vocab])
V = len(rs)


class Reach:
    def __init__(self):
        self.kn = Knapsack.from_file("../knapsack_fm_v0.1.0")
        self.a = self.kn.chart
        self.s = self.kn.mass_scale
        assert self.a.shape[1] == V
        self.blocks = np.logical_or.reduceat(
            self.a, np.arange(0, len(self.a), 64), axis=0
        )

    def valid(self, rem, tol, allow, check=False):
        lower = np.rint((rem - tol) * self.s).astype(int).clip(0)
        upper = np.rint((rem + tol) * self.s).astype(int).clip(0, len(self.a) - 1)
        answer = np.zeros((len(rem), V), bool)
        for k in range(0, len(rem), 4096):
            sl = slice(k, k + 4096)
            lo, hi = lower[sl], upper[sl]
            keep = hi >= lo
            b, e = (lo + 63) // 64, (hi + 1) // 64
            for v, l, h in [
                (self.a, lo, np.minimum(hi + 1, b * 64)),
                (self.blocks, b, e),
                (self.a, np.maximum(lo, e * 64), hi + 1),
            ]:
                offs = np.arange(max(0, int((h - l).max())))
                if not len(offs):
                    continue
                ix = l[:, None] + offs[None]
                answer[sl] |= (
                    v[np.minimum(ix, len(v) - 1)] & (ix < h[:, None])[:, :, None]
                ).any(1)
            answer[sl] &= keep[:, None]
        diff = rem[:, None] - R
        legal = diff > -tol[:, None]
        for offset in R[R < 0]:
            for iso in (0.0, CARBON_MASS_DELTA):
                legal |= (np.abs(diff - iso - offset) < tol[:, None]) & allow[:, None]
        mask = answer & legal
        if check:
            m = type("Model", (), {"residue_set": rs})()
            dec = DualStreamKnapsackBeamSearchDecoder(m, self.kn)
            ids = np.random.RandomState(822).choice(len(rem), 96, replace=False)
            ref = dec._valid_branch_mask(
                *(torch.from_numpy(x[ids]) for x in [rem, tol, allow]), 1
            )
            assert np.array_equal(mask[ids], ref.numpy())
        mask[:, SPECIAL] = False
        return mask


def collect(ds, reach):
    indices = []
    rem = []
    tol = []
    allow = []
    for i, y in enumerate(ds["y"]):
        L = len(y)
        pc = np.r_[0, R[y[::-1]].cumsum()]
        pn = np.r_[0, R[y].cumsum()]
        c, n = np.triu_indices(L)
        n = L - 1 - n
        p = float(ds["pr"][i, 0])
        indices.append((c, n))
        rem.extend(p - H2O_MASS - pc[c] - pn[n])
        tol.extend([p * 5e-5] * len(c))
        allow.extend(n == 0)
    mask = reach.valid(np.array(rem), np.array(tol), np.array(allow), True)
    k = 0
    for i, (c, n) in enumerate(indices):
        l = len(c)
        yield c, n, mask[k : k + l], np.array(rem[k : k + l])
        k += l


def test_item(y, prec, grid, logits):
    c, n, mask, delta = grid
    L = len(y)
    out = Counter(total=1)
    if L > 40:
        out["too_long"] += 1
        return out
    tol = prec * 5e-5

    def closed(r):
        return (abs(r) < tol) | (abs(r - CARBON_MASS_DELTA) < tol)

    if not closed(prec - H2O_MASS - R[y].sum()):
        out["mass_fail"] += 1
        return out
    top = []
    hits = []
    ranks = []
    for side, pos, target in [(0, c, np.array(y[::-1])[c]), (1, n, np.array(y)[n])]:
        l = logits[side, pos].copy()
        valid = mask & ((pos[:, None] == 0) & (side == 1) | ~TERM)
        l[~valid] = -np.inf
        mx = l.max(1)
        first = mx > -np.inf
        ok = (l.argmax(1) == target) & first
        top.append(mx)
        hits.append(ok)
        score = l[np.arange(len(l)), target]
        ranks.append(np.where(np.isfinite(score), (l > score[:, None]).sum(1) + 1, 99))
    codes = np.full((L, L), -1)
    codes[c, n] = np.arange(len(c))
    value = np.zeros((L + 1, L + 1), int)
    for step in reversed(range(L)):
        u = np.arange(step + 1)
        v = step - u
        k = codes[u, v]
        value[u, v] = np.minimum(
            np.maximum(ranks[0][k], value[u + 1, v]),
            np.maximum(ranks[1][k], value[u, v + 1]),
        )
        value[u[closed(delta[k])], v[closed(delta[k])]] = 99
    for r in [1, 2, 3, 5, 98]:
        out["oracle" + str(r)] += int(value[0, 0] <= r)
    for mode in ["best", "c", "n", "alt"]:
        u = v = 0
        for k in range(L):
            idx = codes[u, v]
            if closed(delta[idx]):
                break
            j = {"best": int(top[1][idx] > top[0][idx]), "c": 0, "n": 1, "alt": k % 2}[
                mode
            ]
            if not hits[j][idx]:
                if mode == "best":
                    out["wrong_side" if hits[1 - j][idx] else "both_wrong"] += 1
                    out[
                        (
                            "fail_gap<=3"
                            if L - k <= 3
                            else "fail_gap4-6" if L - k <= 6 else "fail_gap>=7"
                        )
                    ] += 1
                    if value[0, 0] <= 1:
                        out["resc_by_order"] += 1
                    if min(ranks[0][idx], ranks[1][idx]) == 2:
                        out["best_rank2"] += 1
                    if top[j][idx] > math.log(0.9):
                        out["high_conf_miss"] += 1
                break
            u += 1 - j
            v += j
        else:
            out[mode] += 1
    return out


import math


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--models", nargs="+", default=["hc2", "hc1", "mk1"])
    args = ap.parse_args()
    ds = read_data(args.split)
    print(args)
    t = time.time()
    reach = Reach()
    grid = list(collect(ds, reach))
    print("masks", len(grid), round(time.time() - t, 1))
    for name in args.models:
        cache = torch.load(OUT / (name + "_" + args.split + ".pt"), weights_only=False)
        for side in [0, 1] if args.split == "dev" else [0]:
            arr = [
                test_item(
                    y,
                    float(ds["pr"][i, 0]),
                    grid[i],
                    cache[i][side].log_softmax(-1).numpy(),
                )
                for i, y in enumerate(ds["y"])
            ]
            for group, isval in [("HCFM", True), ("nine", False)]:
                cnt = Counter()
                for r, s in zip(arr, ds["species"]):
                    if (s == "hcval") == isval:
                        cnt.update(r)
                print(name, "fullPK" if side == 0 else "noPK", group, dict(cnt))
            assert len(ds["y"]) == sum(a["total"] for a in arr)
            assert all(
                a["oracle1"] >= a["best"]
                and a["oracle1"] >= a["n"]
                and a["oracle1"] >= a["c"]
                for a in arr
            )
            if side == 0:
                torch.save(arr, OUT / ("stat_" + name + "_" + args.split + ".pt"))


if __name__ == "__main__":
    main()
