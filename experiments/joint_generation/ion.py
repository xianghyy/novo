"""A small shared model reading raw fragment matches at the proposed cleavage.
One model for both ends. It has neither sequence context nor residue identity.
"""

from lattice import *
from policy import replay
from audit import get
from torch import nn

H = 1.007276466


def features(sp, pr, parent, cut):
    # Every hypothesis is represented by b-side neutral mass. This includes C extension.
    # cut shape [positions,V]. Peak lookup uses no labels.
    p = pr[parent, 0, None]
    b = cut
    y = p - cut
    ions = (
        torch.stack(
            [
                b,
                y,
                b / 2,
                y / 2,
                b / 3,
                y / 3,
                b - 27.994915,
                b - H2O_MASS,
                y - H2O_MASS,
                b - 17.026549,
                y - 17.026549,
                b + CARBON_MASS_DELTA,
                y + CARBON_MASS_DELTA,
            ],
            -1,
        )
        + H
    )
    mz = sp[:, :, 0] * 2500
    inten = sp[:, :, 1]
    mz = mz.masked_fill(mz == 0, 1e5)
    mz, order = mz.sort(1)
    inten = inten.gather(1, order)
    u = ions.reshape(len(parent), -1)
    j = torch.searchsorted(mz[parent], u)
    feat = []
    pidx = parent[:, None]
    for ix in ((j - 1).clamp(min=0), j.clamp(max=mz.shape[1] - 1)):
        delta = (mz[pidx, ix] - u).abs()
        z = inten[pidx, ix].sqrt()
        legal = (u > 50) & (u < 2500)
        feat.append(
            torch.stack(
                [legal * (delta < thr) * (1 + z) for thr in [0.005, 0.02, 0.1, 0.5]], -1
            )
        )
    peaks = torch.maximum(*feat).reshape(len(parent), V, -1)
    extra = torch.stack(
        [b / p.clamp_min(1), pr[parent, 1, None].expand_as(b) / 4], -1
    ).clamp(-2, 2)
    return torch.cat([peaks, extra], -1)


def design(ds, indices, training):
    parent = []
    cuts = []
    target = []
    meta = []
    for j, i in enumerate(indices):
        seq = ds["y"][i]
        p = float(ds["pr"][i, 0])
        for d, ids in enumerate((seq[::-1], seq)):
            pc = np.r_[0.0, R[ids].cumsum()[:-1]]
            length = len(pc) - (1 if training else 0)
            if not length:
                continue
            cc = pc[:length, None] + R
            cuts.append(cc if d else p - H2O_MASS - cc)
            parent += [j] * length
            target.extend(ids[:length])
            meta.append((i, d, length))
    x = features(
        ds["sp"][indices],
        ds["pr"][indices],
        torch.tensor(parent),
        torch.tensor(np.concatenate(cuts)).float(),
    )
    return x, torch.tensor(target), meta


def net():
    return nn.Sequential(
        nn.Linear(54, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def train():
    ds = read_data("mini")
    net0 = net()
    opt = torch.optim.AdamW(net0.parameters(), lr=0.004)
    t = time.time()
    for st in range(0, 8192, 32):
        x, yy, _ = design(ds, list(range(st, st + 32)), True)
        logits = net0(x).squeeze(-1)
        loss = F.cross_entropy(logits, yy)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if st % 2048 == 0:
            print(
                "fragment probe", st, round(loss.item(), 4), round(time.time() - t, 1)
            )
    torch.save(net0.state_dict(), OUT / "fragment.pt")
    return net0


@torch.no_grad()
def probe(net0, data):
    res = [torch.empty((2, len(y), V)) for y in data["y"]]
    for j in range(0, len(res), 32):
        x, _, meta = design(data, list(range(j, min(len(res), j + 32))), False)
        v = net0(x).squeeze(-1)
        v = v - v.median(1, keepdim=True).values
        offset = 0
        for i, d, n in meta:
            res[i][d] = v[offset : offset + n].clone()
            offset += n
    return res


if __name__ == "__main__":
    torch.set_num_threads(4)
    f = train()
    data = read_data("dev")
    reach = Reach()
    extra = probe(f, data)
    isval = np.array(data["species"]) == "hcval"
    for name in ("hc2", "mk1"):
        cache = get("dev", name)
        for alpha in [0.0, 0.125, 0.25, 0.5, 1.0]:
            frames = [(c[0] + alpha * x,) for c, x in zip(cache, extra)]
            pred = replay(data, frames, reach, "best")
            print(
                name,
                alpha,
                "hcval, nine",
                pred[isval].sum(),
                pred[~isval].sum(),
                flush=True,
            )
