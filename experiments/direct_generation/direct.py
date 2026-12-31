"""Direct generation on the frozen panel. Never passes labels into decoder."""

from panel import *
from adapt import restore
from generate import live
from policy import Reach
import argparse


@torch.inference_mode()
def run(ds, job, reach, bs, split):
    name, policy = job.split(".")
    outpath = BASE / f"{split}.{job}.pt"
    if outpath.exists():
        raise FileExistsError(str(outpath))
    m = restore(name).eval()
    assert m.decoder_mode == "shared"
    m.use_coord = policy == "coord"
    if m.use_coord:
        assert m.meeting is not None
    # Both widths use precisely the same batches across search policies.
    ids = np.argsort(ds["pr"][:, 0].numpy(), kind="stable")
    out = [""] * len(ids)
    if D == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t = time.time()
    counts = []
    for j in range(0, len(ids), bs):
        sub = ids[j : j + bs]
        sp, pr = ds["sp"][sub].to(D), ds["pr"][sub].to(D)
        if policy in ("best", "coord", "n", "c"):
            pred = live(m, sp, pr, reach, policy)
        else:
            from rollout import search

            pred, count = search(m, sp, pr, reach, policy)
            counts.extend(count)
        assert len(sub) == len(pred)
        for i, x in zip(sub, pred):
            out[i] = x
        if j % (bs * 12) == 0:
            print(job, j, round(time.time() - t, 2))
    if D == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t
    torch.save(dict(pred=out, counts=counts, seconds=elapsed), outpath)
    print(
        "finished",
        job,
        len(out),
        "seconds",
        round(elapsed, 2),
        "GiB",
        round(torch.cuda.max_memory_allocated() / 2**30, 2) if D == "cuda" else 0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bs", type=int, default=48)
    p.add_argument("--split", default="panel", choices=["panel", "dev"])
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    ds = (
        torch.load(DEST, map_location="cpu", weights_only=False)
        if a.split == "panel"
        else read_data(a.split)
    )
    r = Reach()
    for j in a.jobs:
        run(ds, j, r, a.bs, a.split)
