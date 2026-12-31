"""Next-token decision only. The two directions exchange distributions before emission."""

from lattice import *


def close(rem, tol):
    return (np.abs(rem) < tol) | (np.abs(rem - CARBON_MASS_DELTA) < tol)


def choose(reach, lp, rem, prec, lens, policy):
    # lp: B x (C,N) x vocab. Units Da. No knowledge of the number of remaining tokens.
    tol = prec * (1.2e-5 if "12" in policy else 5e-5)
    allow = lens[:, 1] == 0
    mask = reach.valid(rem, tol, allow)
    cv = mask & ~TERM
    nv = mask & (~TERM | allow[:, None])
    scores = np.where(np.stack((cv, nv), 1), lp, -np.inf)
    if policy.startswith("pair"):
        # Legal joint next pair. Approximate very long gaps by independent support.
        band = np.nonzero((rem < 850) & (rem > 0))[0]
        if len(band):
            cl = rem[band, None] - R
            p = np.exp(scores[band].astype(np.float64))
            # A C residue that closes the gap and the same N residue describe a single token.
            compat = np.zeros((len(band), V, V), bool)
            b, a = np.where(cv[band])
            comp = reach.valid(cl[b, a], tol[band[b]], allow[band[b]])
            compat[b, a] = comp
            b, a = np.where(close(cl, tol[band, None]) & cv[band])
            compat[b, a, :] = False
            compat[b, a, a] = True
            both = compat * p[:, 0, :, None] * p[:, 1, None, :]
            joint = np.stack([both.sum(2), both.sum(1)], 1)
            ok = joint.max((1, 2)) > 0
            with np.errstate(divide="ignore"):
                scores[band[ok]] = np.log(joint[ok])
    if policy in ("c", "n"):
        scores[:, int(policy == "c")] = -np.inf
    flat = scores.reshape(len(lp), -1)
    side, aa = np.divmod(flat.argmax(1), V)
    return side, aa, np.isfinite(flat.max(1))


def replay(data, cache, reach, policy):
    # Causal exact-token replay terminates permanently on first error.
    # Does not produce metrics for mass-equivalent sequences.
    p = data["pr"][:, 0].numpy().astype("float64")
    lens = np.zeros((len(p), 2), int)
    rem = p - H2O_MASS
    hit = np.zeros(len(p), bool)
    lengths = np.array(list(map(len, data["y"])))
    idx = np.arange(len(p))
    frames = [y[0].log_softmax(-1).numpy() for y in cache]
    tol = p * (1.2e-5 if "12" in policy else 5e-5)
    for t in range(40):
        if len(idx) == 0:
            break
        lp = np.stack([frames[i][[0, 1], lens[i]] for i in idx])
        d, r, ok = choose(reach, lp, rem[idx], p[idx], lens[idx], policy)
        true = np.array(
            [
                data["y"][i][lens[i, 1] if side else -1 - lens[i, 0]]
                for i, side in zip(idx, d)
            ]
        )
        valid = (true == r) & ok
        lens[idx, d] += 1
        rem[idx] -= R[r]
        done = close(rem[idx], tol[idx])
        hit[idx] = valid & done & (lengths[idx] == t + 1)
        idx = idx[valid & ~done & (lengths[idx] > t + 1)]
    return hit


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["hc2", "adapt", "mk1"])
    ap.add_argument(
        "--policies", nargs="+", default=["best", "pair", "best12", "pair12"]
    )
    args = ap.parse_args()
    reach = Reach()
    data = read_data("dev")
    for name in args.models:
        cache = torch.load(OUT / (name + "_dev.pt"), weights_only=False)
        for pol in args.policies:
            pred = replay(data, cache, reach, pol)
            isval = np.array(data["species"]) == "hcval"
            print(
                name,
                pol,
                "hcval, nine",
                pred[isval].sum(),
                pred[~isval].sum(),
                flush=True,
            )
