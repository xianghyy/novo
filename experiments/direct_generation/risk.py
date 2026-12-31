"""First exact-token failure, restricted to true prefixes. Never used to predict."""

from panel import *
from policy import *
from gap import cuts, probe


def collect_stats(ds, cache, grid, evalpred, idx):
    ledger = Counter()
    risk = Counter()
    totals = Counter()
    discrepancies = 0
    for i in idx:
        y = ds["y"][i]
        p = float(ds["pr"][i, 0])
        lp = cache[i][0].log_softmax(-1).numpy()
        g = grid[i]
        stat = test_item(y, p, g, lp)
        discrepancies += int(bool(stat["best"]) != (evalpred[i] == asstr(y)))
        ledger.update(stat)
        hit = cuts(ds, i)
        totals.update(probe(y, p, hit, g, lp))
        if stat["mass_fail"]:
            continue
        # Denominators are all visited, still correct prefixes including the first failed action.
        c, n, valid, delta = g
        mask = np.stack([valid & ~TERM, valid & (~TERM | (n[:, None] == 0))], 1)
        s = np.where(mask, np.stack([lp[0, c], lp[1, n]], 1), -np.inf)
        d, a = np.divmod(s.reshape(len(c), -1).argmax(1), V)
        loc = np.zeros((len(y), len(y)), int)
        loc[c, n] = np.arange(len(c))
        u = v = 0
        for t in range(len(y) - 1):
            k = loc[u, v]
            if close(delta[k], p * 5.0e-5):
                break
            side = d[k]
            ok = a[k] == y[v if side else -1 - u]
            own = hit[side][(u, v)[side]]
            opp = hit[1 - side][(v, u)[side]]
            kind = "visible" if own else "missing"
            pair = kind + ("_opp_visible" if opp else "_opp_missing")
            for cat in [
                kind,
                pair,
                kind + ("_gap7+" if len(y) - t >= 7 else "_gap2-6"),
            ]:
                risk["steps_" + cat] += 1
                risk["errors_" + cat] += int(not ok)
            if not ok:
                break
            u += 1 - side
            v += side
    return dict(
        oracle=dict(ledger),
        first_error=dict(totals),
        at_risk=dict(risk),
        exact_replay_disagreements=discrepancies,
    )


def main():
    ds = torch.load(DEST, map_location="cpu", weights_only=False)
    cache = torch.load(
        BASE / "transfer_diag.pt", map_location="cpu", weights_only=False
    )
    pr = torch.load(BASE / "panel.transfer.best.pt", weights_only=False)["pred"]
    grid = list(collect(ds, Reach()))
    res = {}
    for group, hc in [("nine", False), ("HCFM", True)]:
        idx = [i for i, s in enumerate(ds["species"]) if (s == "HC") == hc]
        res[group] = collect_stats(ds, cache, grid, pr, idx)
        print(group, res[group])
    Path(__file__).with_name("diagnostic.json").write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
