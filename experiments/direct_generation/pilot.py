"""Small matched training-only screen. No panel labels or outcomes used for training."""

from panel import *
from adapt import restore
from policy import *
from order import order_loss
from score import paired

STEPS = 96
BS = 32
LR = 4e-5
RUNS = ["ce", "paths", "ce_mask", "paths_mask"]


def augment(ds):
    # Half of spectra, at most two cuts per view. No artificial peaks.
    rng = np.random.default_rng(39020)
    out = ds["sp"][: BS * STEPS].clone()
    sizes = []
    for i, x in enumerate(out):
        if rng.random() >= 0.5:
            continue
        y = ds["y"][i]
        pos = rng.choice(len(y) - 1, 2, replace=False)
        b = np.cumsum(R[y])[pos]
        f = R[y].sum() - b + H2O_MASS
        z = [1, 2] if int(ds["pr"][i, 1]) > 1 else [1]
        ions = np.stack([mass / k + 1.007276 for mass in (b, f) for k in z])
        mz = x[:, 0].numpy() * 2500
        mask = (np.abs(ions[:, :, None] - mz) < 0.02).any((0, 1))
        if mask.sum() and (mz > 0).sum() - mask.sum() >= 5:
            z = x[~mask].clone()
            x.zero_()
            x[: len(z)] = z
            x[:, 1] = F.normalize(x[:, 1], dim=0)
            sizes.append(int(mask.sum()))
    return out, dict(n_masked=len(sizes), removed=sum(sizes))


def forward(m, x, pr, ys, mask):
    mem = m.encode_memories(x, pr, None)
    h = []
    ms = []
    labels = []
    for d in ("c", "n"):
        y = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor((a if d == "n" else a[::-1]) + [m.eos_idx]) for a in ys],
            batch_first=True,
        ).to(D)
        labels.append(y)
        src = y[:, :-1].masked_fill(y[:, :-1] == m.eos_idx, m.pad_idx)
        h.append(
            m.forward_stream_states(
                d,
                mem["x_" + d + "_mem"],
                mem["x_mask"],
                mem["h_nar"],
                mem["nar_mask"],
                src,
                pr,
                add_bos=True,
            )
        )
        ms.append(F.pad(m.res_masses[src].cumsum(1), (1, 0)))
    logits = torch.stack(
        m._run_meeting(
            *h, (pr[:, 0:1] - H2O_MASS - sum(ms)).clamp_min(0), *ms, pr, mem
        ),
        1,
    ).float()
    target = torch.stack(labels, 1)
    lens = torch.tensor(list(map(len, ys)), device=D)
    ce = F.cross_entropy(logits.flatten(0, 2), target.flatten(), ignore_index=m.pad_idx)
    path = order_loss(logits, target, lens, mask)
    return ce, path


def fit(tag, ds, aug, dev):
    torch.manual_seed(822)
    m = restore("transfer").eval()
    assert (
        m.decoder_mode == "shared"
        and m.meeting is None
        and not m.use_coord
        and m.use_nar
    )
    m.requires_grad_(False)
    for block in [m.shared_final_norm, m.c_head, m.n_head, *m.shared_layers[-2:]]:
        block.requires_grad_(True)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=LR, weight_decay=0.01, betas=(0.9, 0.98), fused=True
    )
    valid = torch.as_tensor(~SPECIAL, device=D)
    data = aug if tag.endswith("mask") else ds["sp"]
    t = time.time()
    print(tag, "trainable", sum(x.numel() for x in params))
    last = []
    for step in range(1, STEPS + 1):
        sl = slice((step - 1) * BS, step * BS)
        opt.zero_grad(set_to_none=True)
        ce, path = forward(m, data[sl].to(D), ds["pr"][sl].to(D), ds["y"][sl], valid)
        # Both arms evaluate both losses and keep identical graphs.
        a = 0.5 if tag.startswith("paths") else 0.0
        loss = (1 - a) * ce + a * path
        loss.backward()
        warm = max(1, STEPS // 20)
        rate = (
            step / warm
            if step <= warm
            else 0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / (STEPS - warm)))
        )
        opt.param_groups[0]["lr"] = LR * rate
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        last.append([ce.item(), path.item()])
        if step in (1, 32, 64, STEPS):
            print(
                tag, step, round(time.time() - t, 2), np.mean(last[-32:], 0), flush=True
            )
    torch.save(
        {k: v.detach().cpu() for k, v in m.named_parameters() if v.requires_grad},
        BASE / f"adapt_{tag}.pt",
    )
    return extract(m, dev, 48)


def main():
    dev = read_data("dev")
    ds = read_data("mini")
    assert BS * STEPS <= len(ds["sp"])
    assert not {backbone(t) for t in dev["seq"]} & {
        backbone(t) for t in ds["seq"][: BS * STEPS]
    }
    aug, counts = augment(ds)
    print("augmentation", counts)
    reach = Reach()
    strata = np.array(dev["species"])
    nine = strata != "hcval"
    stats = dict(augmentation=counts, runs={}, steps=STEPS, batch=BS, lr=LR)
    runs = {}
    for tag in ["initial"] + RUNS:
        file = BASE / f"{tag}_dev_replay.pt"
        if file.exists():
            cache = torch.load(file, weights_only=False)
        else:
            cache = (
                extract(restore("transfer").eval(), dev, 48)
                if tag == "initial"
                else fit(tag, ds, aug, dev)
            )
            torch.save(cache, file)
        runs[tag] = hit = replay(dev, cache, reach, "best")
        counts = dict(nine=int(hit[nine].sum()), hcval=int(hit[~nine].sum()))
        for ref in ["initial", "ce", "paths", "ce_mask"]:
            if ref in runs and ref != tag:
                counts["vs_" + ref] = paired(hit[nine], runs[ref][nine], strata[nine])
        print(tag, counts, flush=True)
        stats["runs"][tag] = counts
    Path(__file__).with_name("pilot.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
