"""Check intervention strength on the previously used dev panel. No evaluation panel here."""

from panel import *
from policy import *
from bridge import Prefix, probs, fuse


def dev(tag):
    ds = read_data("dev")
    p = ds["pr"][:, 0].double().numpy()
    ctc = torch.load(BASE / (tag + "_dev_ctc.pt"), weights_only=True).numpy()
    fs = torch.load(OUT / (tag + "_dev.pt"), weights_only=False)
    frames = [f[0].log_softmax(-1).numpy() for f in fs]
    lengths = np.array([len(y) for y in ds["y"]])
    mask = np.array(ds["species"]) != "hcval"
    for w in (0.0, 0.1, 0.25, 0.5, 1.0):
        for style in ["ref"] if not w else ["own", "joint"]:
            hit = np.zeros(len(p), bool)
            rem = p - H2O_MASS
            lens = np.zeros((len(p), 2), int)
            ix = np.flatnonzero(p > 0)
            state = Prefix(probs(ctc))
            for t in range(40):
                if not len(ix):
                    break
                lp = np.stack([frames[j][[0, 1], lens[j]] for j in ix])
                if w:
                    lp = fuse(lp, state.cond(ix, style == "joint"), w)
                side, aa, ok = choose(reach, lp, rem[ix], p[ix], lens[ix], "best")
                y = np.array(
                    [
                        ds["y"][j][lens[j, 1] if d else -1 - lens[j, 0]]
                        for j, d in zip(ix, side)
                    ]
                )
                good = (aa == y) & ok
                if w:
                    state.append(ix[good], side[good], aa[good])
                lens[ix, side] += 1
                rem[ix] -= R[aa]
                done = close(rem[ix], p[ix] * 5.0e-5)
                hit[ix] = good & done & (lengths[ix] == t + 1)
                ix = ix[good & ~done & (lengths[ix] > t + 1)]
            if not w:
                base = hit
            print(
                tag,
                w,
                style,
                hit[mask].sum(),
                hit[~mask].sum(),
                "nine gained lost",
                int((hit & ~base & mask).sum()),
                int((~hit & base & mask).sum()),
            )


if __name__ == "__main__":
    reach = Reach()
    for tag in ["mk1", "hc2"]:
        dev(tag)
