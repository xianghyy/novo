"""Retrospective geometry of gaps at the first strict error. Never a search feature."""

from panel import *
from policy import *
from gap import cuts


def describe(ds, i, grid, logp):
    y = ds["y"][i]
    L = len(y)
    c, n, mask, rem = grid
    valid = np.stack((mask & ~TERM, mask & (~TERM | (n == 0)[:, None])), 1)
    raw = np.stack([logp[0, c], logp[1, n]], 1)
    s = np.where(valid, raw, -np.inf)
    d, r = np.divmod(s.reshape(len(c), -1).argmax(1), V)
    table = np.zeros((L, L), int)
    table[c, n] = np.arange(len(c))
    hit = cuts(ds, i)
    u = v = 0
    for t in range(L - 1):
        k = table[u, v]
        side = d[k]
        truth = y[v : L - u][:: 1 if side else -1]
        if r[k] == truth[0]:
            u += 1 - side
            v += side
            continue
        if hit[0][u] or hit[1][v]:
            break
        stats = Counter(total=1)
        # Only cleavage sites strictly inside the ungenerated interval are queried.
        vis = hit[1][v : L - u - 1]
        assert not vis[0] and not vis[-1]
        for name, obs in [
            ("chosen", vis if side else vis[::-1]),
            ("either", vis | vis[::-1]),
        ]:
            if not obs.any():
                stats[name + "_none_in_gap"] += 1
            else:
                z = int(np.argmax(obs)) + 1
                stats[name + "_" + (str(z) if z <= 3 else "4plus")] += 1
        if len(truth) >= 3 and (vis if side else vis[::-1])[1]:
            stats["chosen_two_step"] += 1
            stats["chosen_two_step_predicted_second"] += int(r[k] == truth[1])
        stats["predicted_second"] += int(r[k] == truth[1])
        stats["rank_2_chosen"] += int(
            np.isfinite(s[k, side, truth[0]])
            and (s[k, side] > s[k, side, truth[0]]).sum() == 1
        )
        stats["remaining_ge_7"] += int(L - t >= 7)
        stats["remaining_2"] += int(L - t == 2)
        return stats
    return Counter()


if __name__ == "__main__":
    ds = torch.load(DEST, map_location="cpu", weights_only=False)
    cache = torch.load(BASE / "transfer_diag.pt", weights_only=False)
    ctr = Counter()
    for i, g in enumerate(collect(ds, Reach())):
        if ds["species"][i] == "HC":
            continue
        ctr.update(describe(ds, i, g, cache[i][0].log_softmax(-1).numpy()))
    ref = json.loads(Path(__file__).with_name("diagnostic.json").read_text())
    assert ctr["total"] == ref["nine"]["first_error"]["both_missing"]
    print(dict(ctr))
    Path(__file__).with_name("gaps.json").write_text(
        json.dumps(dict(ctr), indent=2, sort_keys=True) + "\n"
    )
