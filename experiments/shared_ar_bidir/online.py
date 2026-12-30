"""Run in the same environment as end_beam.py. Supports importing it or joining these functions to the common file for stdin execution."""

if "Online" not in globals():
    from end_beam import *
from bisect import bisect_left


def bridge(rows, check):
    sp, pr, gold = batch(rows)
    B = len(pr)
    net = Online(sp, pr)
    if check:
        net.check()
    names = ["plain", "live"]
    base = pr[:, 0].double().numpy() - H2O_MASS
    tol = pr[:, 0].double().numpy() * 5.0e-5
    beams = {(b, z, d): {(): 0.0} for b in range(B) for z in names for d in "cn"}
    hist = defaultdict(dict)
    done = defaultdict(dict)
    counts = Counter()

    @lru_cache(None)
    def wt(t):
        return sum(mass[a] for a in t)

    def iso(b, r):
        return abs(r) < tol[b] or abs(r - CARBON_MASS_DELTA) < tol[b]

    for step in range(40):
        ordered = {}
        for (b, z, d), pool in list(beams.items()):
            if not pool:
                continue
            for t in pool:
                ordered[b, d, t] = base[b] - wt(t)
        if not ordered:
            break
        net.predict(ordered)
        v = dec._valid_branch_mask(
            torch.tensor(list(ordered.values()), dtype=torch.double),
            torch.tensor([tol[b] for b, d, t in ordered], dtype=torch.double),
            torch.tensor([d == "n" and not t for b, d, t in ordered]),
            1,
        )
        v[:, [dec.pad_idx, dec.sos_idx, dec.eos_idx]] = False
        v[:, dec.suppressed_residue_indices] = False
        opts = {}
        for key, mask in zip(ordered, v.numpy()):
            b, d, t = key
            good = [
                a
                for a in np.flatnonzero(mask).tolist()
                if a not in tm or (d == "n" and not t)
            ]
            opts[key] = sorted(good, key=net.lp[key].__getitem__, reverse=True)[:6]
        # Read a snapshot from the PREVIOUS round. Both directions advance synchronously.
        nxt = {}
        for (b, z, d), pool in beams.items():
            counts[z] += len(pool)
            other = "n" if d == "c" else "c"
            archive = hist[b, z, other]
            cands = []
            for t, s in pool.items():
                key = b, d, t
                # When prefix mass and an opposite history close the gap,
                # the opposite end already produced the token we are about to predict.
                agree = {}
                if z == "live":
                    for h, u in archive.items():
                        if iso(b, base[b] - wt(t) - wt(h)) and len(t) + len(h) <= 40:
                            # Use only an actually generated opposite continuation.
                            p = math.exp(float(net.lp[b, other, h[:-1]][h[-1]]))
                            agree[h[-1]] = max(agree.get(h[-1], 0), p)
                for a in opts[key]:
                    lp = s + float(net.lp[key][a])
                    bonus = math.log1p(4.0 * agree.get(a, 0.0))
                    counts[z + "_endorsed"] += int(bonus > 0)
                    cands.append((lp + bonus, lp, t + (a,)))
            raw = sorted(cands, key=lambda x: (x[1], x[2]), reverse=True)[:3]
            rank = sorted(cands, reverse=True)[:3]
            if set(rank) != set(raw):
                counts[z + "_changed"] += 1
                counts[b, z, "changed"] = 1
            nxt[b, z, d] = {t: s for _, s, t in rank}
        beams = {}
        for (b, z, d), pool in nxt.items():
            hist[b, z, d].update(pool)
            todo = {}
            for t, s in pool.items():
                if iso(b, base[b] - wt(t)):
                    done[b, z, d][t] = s
                else:
                    todo[t] = s
            if todo:
                beams[b, z, d] = todo
    finalists = {}
    for b in range(B):
        for z in names:
            pool = {}
            for d in "cn":
                for t, s in sorted(done[b, z, d].items(), key=lambda x: -x[1])[:3]:
                    seq = t if d == "n" else t[::-1]
                    pool[seq] = max(pool.get(seq, -math.inf), s)
            if z == "plain":
                finalists[b, "union"] = sorted(pool, key=pool.get, reverse=True)[:5]
            for n, s in hist[b, z, "n"].items():
                for c, u in hist[b, z, "c"].items():
                    if len(n) + len(c) > 40 or not iso(b, base[b] - wt(n) - wt(c)):
                        continue
                    seq = n + c[::-1]
                    pool[seq] = max(s + u, pool.get(seq, -math.inf))
            finalists[b, z] = sorted(pool, key=pool.get, reverse=True)[:5]
    keys = [(b, t) for (b, z), pool in finalists.items() for t in pool]
    scores = net.score(keys)
    out = []
    for b, g in enumerate(gold):
        gt = seqstr(g)

        def match(t):
            a = parse_unimod_tokens(gt)
            p = parse_unimod_tokens(seqstr(t))
            return int(
                bool(p) and len(p) == len(a) and metric._novor_match(a, p) == len(a)
            )

        record = {}
        for z in ["union", "plain", "live"]:
            pool = finalists[b, z]

            def win(t):
                return scores[b, t]

            def calibrated(t):
                return scores[b, t] - 1.1 * int(
                    abs(base[b] - wt(t)) > (base[b] + H2O_MASS) * 1.0e-5
                )

            record[z] = [
                match(max(pool, key=win, default=())),
                int(any(match(t) for t in pool)),
                int(not pool),
                match(max(pool, key=calibrated, default=())),
                len(pool),
            ]
        record["changed"] = [
            counts[b, "live", "changed"],
            int(set(finalists[b, "plain"]) != set(finalists[b, "live"])),
        ]
        out.append(record)
    return out, Counter({k: v for k, v in counts.items() if type(k) == str})


def summarize(name, records, cnt):
    b = np.array([r["plain"] for r in records])
    print(
        "DATA",
        name,
        len(records),
        dict(cnt),
        "affected spectra (beam,finals)",
        np.array([r["changed"] for r in records]).sum(0).tolist(),
    )
    print(
        "metrics: rerank, oracle, empty, 10ppm_soft_rerank, n_final; wins/losses per metric vs plain"
    )
    for z in ["union", "plain", "live"]:
        x = np.array([r[z] for r in records])
        print(z, x.sum(0).tolist(), (x > b).sum(0).tolist(), (x < b).sum(0).tolist())


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=8311)
    ap.add_argument("--sets", nargs="+", default=["bacillus_subtilis", "val"])
    args = ap.parse_args()
    print(args)
    t0 = time.time()
    for name in args.sets:
        rows = data(name, args.n, args.seed)
        records = []
        cnt = Counter()
        for i in range(0, len(rows), args.bs):
            rec, c = bridge(rows[i : i + args.bs], i == 0)
            records += rec
            cnt.update(c)
            print(name, len(records), "elapsed", round(time.time() - t0, 2))
        summarize(name, records, cnt)
