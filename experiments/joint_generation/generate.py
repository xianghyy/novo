"""Free generation, no teacher inputs, no rescoring, same masks for both models."""

from adapt import restore
from policy import *


@torch.inference_mode()
def live(m, sp, pr, reach, pol):
    B = len(sp)
    mem = m.encode_memories(sp, pr, None)
    p = pr[:, 0].cpu().double().numpy()
    tol = p * (1.2e-5 if "12" in pol else 5e-5)
    seq = np.zeros((B, 2, 40), np.int64)
    lens = np.zeros((B, 2), np.int64)
    mass = np.zeros((B, 2))
    target = p - H2O_MASS
    alive = np.flatnonzero(p > 0)
    outputs = [""] * B

    def gpu(t):
        return torch.as_tensor(t, device=D)

    for t in range(40):
        if not len(alive):
            break
        ii = gpu(alive)
        ctx = {k: v.index_select(0, ii) for k, v in mem.items() if torch.is_tensor(v)}
        lc, ln = lens[alive].T
        mc, mn = mass[alive].T
        rem = target[alive] - mc - mn
        yc = gpu(seq[alive, 0, : lc.max()]) if lc.max() else None
        yn = gpu(seq[alive, 1, : ln.max()]) if ln.max() else None
        a, b = m.score_dual_step(
            yc, gpu(lc), yn, gpu(ln), gpu(rem), pr[ii], ctx, gpu(mc), gpu(mn)
        )
        lp = torch.stack([a, b], 1).cpu().numpy()
        d, r, ok = choose(reach, lp, rem, p[alive], lens[alive], pol)
        seq[alive, d, lens[alive, d]] = r
        lens[alive, d] += 1
        mass[alive, d] += R[r]
        done = close(rem - R[r], tol[alive])
        for idx in alive[ok & done]:
            c, n = lens[idx]
            outputs[idx] = asstr(seq[idx, 1, :n]) + asstr(seq[idx, 0, :c][::-1])
        alive = alive[ok & ~done]
    return outputs


def bench(tag, ds, split, args, reach):
    name, policy = tag.split(".")
    m = restore(name)
    assert policy in ("best", "coord", "c", "n", "pair", "best12", "pair12")
    if policy == "coord":
        assert m.meeting is not None
        m.use_coord = True
    assert m.decoder_mode == "shared"
    if args.beam > 1:
        dec = knap(m)
    ids = np.argsort(ds["pr"][:, 0].numpy(), kind="stable")
    if args.limit:
        ids = np.concatenate(
            [
                np.flatnonzero(np.array(ds["species"]) == s)[: args.limit]
                for s in sorted(set(ds["species"]) - {"hcval"})
            ]
        )
        ids = ids[np.argsort(ds["pr"][ids, 0].numpy(), kind="stable")]
    out = [""] * len(ds["pr"])
    t = time.time()
    for j in range(0, len(ids), args.bs):
        sub = ids[j : j + args.bs]
        sp, pr = ds["sp"][sub].to(D), ds["pr"][sub].to(D)
        if args.beam == 1:
            pred = live(m, sp, pr, reach, policy)
        else:
            assert policy in ("best", "coord", "c", "n")
            branch = {"c": "c_only", "n": "n_only"}.get(policy, "best_end_per_beam")
            dec_out = dec.decode(
                sp,
                pr,
                beam_size=args.beam,
                max_length=40,
                mass_tolerance=5e-5,
                max_isotope=1,
                return_beam=False,
                branch_mode=branch,
            )
            pred = ["".join(x) for x in dec_out["predictions"]]
        for i, x in zip(sub, pred):
            out[i] = x
        if j and j % (args.bs * 8) == 0:
            print(tag, j, round(time.time() - t, 2), flush=True)
    suffix = f"_b{args.beam}" + (f"_first{args.limit}" if args.limit else "")
    torch.save(out, OUT / (tag + "_" + split + suffix + ".pt"))
    ok = np.array([x == asstr(toks) for x, toks in zip(out, ds["y"])])
    ix = np.array(ds["species"]) == "hcval"
    print(
        "finished",
        tag,
        "exact HCval / nine",
        ok[ix].sum(),
        ok[~ix].sum(),
        "seconds",
        round(time.time() - t, 1),
        "GB",
        round(torch.cuda.max_memory_allocated() / 1e9, 2),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", default="confirm")
    a.add_argument("--jobs", nargs="+", default=["hc2.best", "adapt.best", "mk1.best"])
    a.add_argument("--bs", type=int, default=80)
    a.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Number of spectra per species in a 9-species-only run",
    )
    a.add_argument("--beam", type=int, default=1)
    args = a.parse_args()
    print(args)
    d = read_data(args.split)
    reach = Reach() if args.beam == 1 else None
    for job in args.jobs:
        bench(job, d, args.split, args, reach)
