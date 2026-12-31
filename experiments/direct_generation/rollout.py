"""Two active states per spectrum. No complete-sequence neural evaluation."""

from policy import *


def expand(lp, reach, rem, tol, lens, terminal=False):
    allow = lens[:, 1] == 0
    ok = reach.valid(rem, tol, allow)
    both = np.stack((ok & ~TERM, ok & (~TERM | allow[:, None])), 1)
    if terminal:
        # A reverse stream may finish with an N-terminal modification after
        # emitting residues, provided the forward stream has not started.
        last = close(rem[:, None] - R, tol[:, None])
        both[:, 0] |= TERM & last & (allow & (lens[:, 0] > 0))[:, None]
    scores = np.where(both, lp, -np.inf)
    side = scores.max(2).argmax(1)
    return scores, side


def directional(m, side, yc, lc, yn, ln, rem, pr, ctx, mc, mn):
    """Compute just one AR stream. The physical kernel consumes both masses but has
    separate passes. No decoder state or predicted logits from the other side are read.
    """
    assert not m.use_coord and m.meeting is None and not m.use_bf16
    d = "n" if side else "c"
    y = yn if side else yc
    n = ln if side else lc
    h = m.forward_stream_states(
        d,
        ctx["x_" + d + "_mem"],
        ctx["x_mask"],
        ctx["h_nar"],
        ctx["nar_mask"],
        y,
        pr,
        add_bos=(y is not None),
    )
    sel = h[torch.arange(len(n), device=n.device), n].unsqueeze(1)
    # The second, unused projection is harmless with the coordinator disabled.
    logits = m._run_meeting(
        sel,
        sel,
        rem.float()[:, None],
        mc.float()[:, None],
        mn.float()[:, None],
        pr,
        ctx,
    )[side]
    lp = logits[:, 0].float().log_softmax(-1)
    blocked = torch.full_like(lp, -torch.inf)
    return (blocked, lp) if side else (lp, blocked)


@torch.inference_mode()
def search(m, sp, pr, reach, mode):
    assert mode in ("look2", "beam2", "greedy", "n2", "c2", "c2term", "dualterm")
    B = len(sp)
    width = 1 if mode in ("greedy", "dualterm") else 2
    mem = m.encode_memories(sp, pr, None)
    p = pr[:, 0].cpu().double().numpy()
    tol = p * 5e-5
    # Each row owns 'width' slots. Score is log P on the native AR path.
    seq = np.zeros((B, width, 2, 40), np.int64)
    lens = np.zeros((B, width, 2), np.int64)
    mass = np.zeros((B, width, 2))
    score = np.full((B, width), -np.inf)
    score[:, 0] = 0.0
    done = np.zeros((B, width), bool)
    last = np.zeros((B, width), int)
    count = np.zeros(B, int)
    bi = np.arange(B)[:, None]

    def gpu(x):
        return torch.as_tensor(x, device=D)

    for t in range(40):
        row, slot = np.nonzero((~done) & np.isfinite(score))
        if len(row) == 0:
            break
        np.add.at(count, row, 1)
        ii = gpu(row)
        ctx = {k: v.index_select(0, ii) for k, v in mem.items() if torch.is_tensor(v)}
        le = lens[row, slot]
        lc, ln = le.T
        mc, mn = mass[row, slot].T
        rem = p[row] - H2O_MASS - mc - mn
        yc = gpu(seq[row, slot, 0, : lc.max()]) if lc.max() else None
        yn = gpu(seq[row, slot, 1, : ln.max()]) if ln.max() else None
        args = (yc, gpu(lc), yn, gpu(ln), gpu(rem), pr[ii], ctx, gpu(mc), gpu(mn))
        if mode in ("n2", "c2", "c2term"):
            a, b = directional(m, int(mode == "n2"), *args)
        else:
            a, b = m.score_dual_step(*args)
        lp = torch.stack((a, b), 1).cpu().numpy()
        if not np.all(np.isfinite(lp) | np.isneginf(lp)):
            raise FloatingPointError()
        logp, d = expand(lp, reach, rem, tol[row], le, mode.endswith("term"))
        # For lookahead, live slots descend from the same immediate parent.
        # Choose exactly one of them BEFORE generating any further children.
        allow = np.isfinite(score)
        j = np.arange(len(row))
        if mode == "look2" and t:
            utility = score.copy()
            utility[row, slot] += logp[j, last[row, slot]].max(1)
            winner = utility.argmax(1)
            allow &= np.arange(width)[None, :] == winner[:, None]
        # Completed hypotheses absorb one slot with no additional score.
        val = np.full((B, width, V), -np.inf)
        val[:, :, 0] = np.where(done & allow, score, -np.inf)
        val[row, slot] = np.where(
            allow[row, slot, None], logp[j, d] + score[row, slot, None], -np.inf
        )
        dd = last.copy()
        dd[row, slot] = d
        flat = val.reshape(B, -1)
        order = np.argsort(-flat, axis=1, kind="stable")[:, :width]
        parent, tok = np.divmod(order, V)
        score = flat[bi, order]
        last = dd[bi, parent]
        seq = seq[bi, parent]
        lens = lens[bi, parent]
        mass = mass[bi, parent]
        done = done[bi, parent]
        rr, ss = np.nonzero(np.isfinite(score) & ~done)
        di = last[rr, ss]
        aa = tok[rr, ss]
        seq[rr, ss, di, lens[rr, ss, di]] = aa
        lens[rr, ss, di] += 1
        mass[rr, ss, di] += R[aa]
        gap = p[rr] - H2O_MASS - mass[rr, ss, 0] - mass[rr, ss, 1]
        done[rr, ss] = close(gap, tol[rr])
    outputs = [""] * B
    for i in range(B):
        closed = np.flatnonzero(done[i] & np.isfinite(score[i]))
        if len(closed):
            k = closed[0]
            c, n = lens[i, k]
            outputs[i] = asstr(seq[i, k, 1, :n]) + asstr(seq[i, k, 0, :c][::-1])
    return outputs, count
