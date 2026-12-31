"""Two-ended CTC prefix probabilities without calling the AR model or reading labels.
Direction 0 reads C-to-N, direction 1 N-to-C. Blank is column 0.
"""

import numpy as np


def probs(logits, temperature=1.0, specials=(1, 2)):
    z = np.array(logits, dtype=np.float64) / temperature
    z[:, :, list(specials)] = -np.inf
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


class Prefix:
    def __init__(self, frames):
        B, T, V = frames.shape
        self.p = np.stack([frames[:, ::-1], frames], 1)
        self.last = np.zeros((B, 2), int)
        self.f = np.zeros((B, 2, T))  # first hit of a prefix at this time
        self.bef = np.ones((B, 2, T))  # prefix ending in blank, before t
        self.bef[:, :, 1:] = np.cumprod(self.p[:, :, :-1, 0], axis=2)
        self.live = np.zeros_like(self.bef)  # prefix ending with nonblank, before t

    def cond(self, ids, both=True):
        # Contract the table over time; only the repeated symbol needs special treatment.
        a = self.p[ids]
        b = self.bef[ids]
        l = self.live[ids]
        k = self.last[ids]
        i = np.arange(len(ids))[:, None]
        j = np.array([0, 1])[None, :]
        if both:
            f = self.f[ids, ::-1, ::-1]
            other = k[:, ::-1]
            r = np.cumsum(f[:, :, ::-1], 2)[:, :, ::-1]
            r = np.concatenate([r[:, :, 1:], np.zeros_like(r[:, :, :1])], 2)
            r[other == 0] = 1.0
            # If symbols are identical the middle needs a non-matching frame.
            repeat = a[i, j, :, other]
            safe = np.zeros_like(r)
            for t in range(a.shape[2] - 2, -1, -1):
                p = repeat[:, :, t + 1]
                safe[:, :, t] = p * safe[:, :, t + 1] + (1.0 - p) * r[:, :, t + 1]
            safe[other == 0] = 1.0
        else:
            r = np.ones_like(b)
        z = np.einsum("bdt,bdtv->bdv", (b + l) * r, a)
        z[i, j, k] = (b * r * a[i, j, :, k]).sum(2)
        if both:
            h = b + l * (other != k)[:, :, None]
            z[i, j, other] = (h * safe * repeat).sum(2)
        z[:, :, 0] = 0.0
        den = z.sum(2, keepdims=True)
        return np.divide(z, den, out=np.zeros_like(z), where=den > 0)

    def append(self, ids, d, aa):
        if len(ids) == 0:
            return
        a = self.p[ids, d, :, aa]
        blank = self.p[ids, d, :, 0]
        hit = a * (
            self.bef[ids, d] + (self.last[ids, d] != aa)[:, None] * self.live[ids, d]
        )
        # Scale per prefix. It cancels when we condition on the accepted histories.
        hit /= np.maximum(1e-280, hit.max(1, keepdims=True))
        b = np.zeros_like(hit)
        l = np.zeros_like(hit)
        for t in range(1, hit.shape[1]):
            b[:, t] = blank[:, t - 1] * (b[:, t - 1] + l[:, t - 1])
            l[:, t] = a[:, t - 1] * l[:, t - 1] + hit[:, t - 1]
        self.f[ids, d] = hit
        self.bef[ids, d] = b
        self.live[ids, d] = l
        self.last[ids, d] = aa


def fuse(lp, q, weight):
    z = np.log(q.clip(1e-30))
    z = (z - z.max(-1, keepdims=True)).clip(-6, 0)
    x = lp + weight * z
    return x - np.logaddexp.reduce(x, axis=-1, keepdims=True)


def test():
    from itertools import product, groupby

    rng = np.random.default_rng(303)
    total = 0
    worst = 0.0
    for T in range(1, 8):
        p = rng.dirichlet([1.0, 1.0, 1.0], size=T)
        paths = []
        for seq in product(range(3), repeat=T):
            y = tuple(k for k, _ in groupby(seq) if k)
            paths.append((y, p[np.arange(T), seq].prod()))
        for nc, nn in product(range(3), repeat=2):
            for fixed in product([1, 2], repeat=nc + nn):
                c, n = fixed[:nc], fixed[nc:]
                s = Prefix(p[None])
                ids = np.array([0])
                for d, seq in enumerate((c, n)):
                    for x in seq:
                        s.append(ids, np.array([d]), np.array([x]))
                for both in [False, True]:
                    pred = s.cond(ids, both)[0]
                    for d in [0, 1]:
                        left = n if both or d == 1 else ()
                        right = c if both or d == 0 else ()
                        ref = np.zeros(3)
                        for y, w in paths:
                            if len(y) <= len(left) + len(right):
                                continue
                            if (
                                y[: len(left)] == left
                                and y[::-1][: len(right)] == right
                            ):
                                ref[y[len(left)] if d else y[-1 - len(right)]] += w
                        if ref.sum():
                            ref /= ref.sum()
                        worst = max(worst, float(np.abs(pred[d] - ref).max()))
                        total += 1
    print("enumeration tests", total, "maximum absolute error", worst)
    assert worst < 1e-10


if __name__ == "__main__":
    test()
