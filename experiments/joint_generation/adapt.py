"""One short supervised pass. No coordinator, paired directions share all AR blocks."""

from shared import *
import argparse, math


def restore(tag):
    if tag == "transfer":
        from transfer import load_transfer

        return load_transfer()
    if tag in ("hc1", "mk1", "hc2"):
        return model(tag)
    ck = torch.load(OUT / (tag + ".pt"), map_location="cpu", weights_only=False)
    m = model(ck["source"])
    result = m.load_state_dict(ck["params"], strict=False)
    assert not result.unexpected_keys
    return m


def fit(args):
    m = model(args.source)
    assert m.decoder_mode == "shared" and m.use_nar and not m.use_coord
    m.requires_grad_(False)
    blocks = [m.shared_final_norm, m.c_head, m.n_head] + list(
        m.shared_layers[-args.layers :]
    )
    if args.spectral:
        # Permit the FM autograd path. Child modules remain in eval mode as in the AR control.
        m.training = True
        m.encoder_trainable = True
        blocks = [m.spec_encoder.encoder.layers[-1], m.phys_refiner]
    for block in blocks:
        block.requires_grad_(True)
    params = [p for p in m.parameters() if p.requires_grad]
    print(
        "trainable",
        sum(p.numel() for p in params),
        "frozen",
        sum(p.numel() for p in m.parameters() if not p.requires_grad),
    )
    opt = torch.optim.AdamW(
        params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98), fused=True
    )
    ds = read_data("mini")
    assert len(ds["y"]) >= args.steps * args.bs
    t = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        sl = slice((step - 1) * args.bs, step * args.bs)
        opt.zero_grad(set_to_none=True)
        micro = args.bs // 2 if args.spectral else args.bs
        assert args.bs % micro == 0
        total_tokens = sum(2 * (len(y) + 1) for y in ds["y"][sl])
        running = 0.0
        for st in range(sl.start, sl.stop, micro):
            sl = slice(st, st + micro)
            sp = ds["sp"][sl].to(D)
            pr = ds["pr"][sl].to(D)
            ys = ds["y"][sl]
            mem = m.encode_memories(sp, pr, None)
            hs = []
            masses = []
            labels = []
            for d in ["c", "n"]:
                seq = torch.nn.utils.rnn.pad_sequence(
                    [
                        torch.tensor((y if d == "n" else y[::-1]) + [m.eos_idx])
                        for y in ys
                    ],
                    batch_first=True,
                ).to(D)
                labels.append(seq)
                x = seq[:, :-1].masked_fill(seq[:, :-1] == m.eos_idx, m.pad_idx)
                h = m.forward_stream_states(
                    d,
                    mem["x_" + d + "_mem"],
                    mem["x_mask"],
                    mem["h_nar"],
                    mem["nar_mask"],
                    x,
                    pr,
                    add_bos=True,
                )
                hs.append(h)
                masses.append(F.pad(m.res_masses[x].cumsum(1), (1, 0)))
            lc, ln = m._run_meeting(
                *hs,
                (pr[:, 0:1] - H2O_MASS - sum(masses)).clamp_min(0.0),
                *masses,
                pr,
                mem
            )
            out = torch.cat((lc, ln), 0)
            truth = torch.cat(labels, 0)
            assert (truth == m.eos_idx).sum().item() == 2 * len(ys)
            loss = (
                F.cross_entropy(
                    out.flatten(0, 1),
                    truth.flatten(),
                    ignore_index=m.pad_idx,
                    reduction="sum",
                )
                / total_tokens
                if args.spectral
                else F.cross_entropy(
                    out.flatten(0, 1), truth.flatten(), ignore_index=m.pad_idx
                )
            )
            loss.backward()
            running += loss.item()
        warm = max(1, args.steps // 20)
        mult = (
            step / warm
            if step <= warm
            else 0.1
            + 0.45 * (1 + math.cos(math.pi * (step - warm) / (args.steps - warm)))
        )
        opt.param_groups[0]["lr"] = args.lr * mult
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(running)
        if step in (1, 16, args.steps) or step % 64 == 0:
            print(
                "step",
                step,
                "recent CE",
                round(np.mean(losses[-64:]), 5),
                "grad",
                round(gn.item(), 3),
                "seconds",
                round(time.time() - t, 1),
                "GB",
                round(torch.cuda.max_memory_allocated() / 1.0e9, 2),
                flush=True,
            )
    torch.save(
        dict(
            params={
                k: v.detach().cpu() for k, v in m.named_parameters() if v.requires_grad
            },
            source=args.source,
            config=vars(args),
        ),
        OUT / (args.tag + ".pt"),
    )
    return m.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectral", action="store_true")
    ap.add_argument("--tag", default="adapt")
    ap.add_argument("--source", default="hc2")
    ap.add_argument("--steps", type=int, default=512)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-5)
    a = ap.parse_args()
    print(a)
    m = fit(a)
    for s in ["dev", "confirm"]:
        torch.save(extract(m, read_data(s)), OUT / (a.tag + "_" + s + ".pt"))
