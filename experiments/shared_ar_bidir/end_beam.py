"""Read only. CPU-only experiment. CPU checks, run with python -B in InstaNovo/hcfm_fm_study.
Requires the project environment and local prediction files. Does not train or change model files.
"""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="1",
    HF_HUB_OFFLINE="1",
)


import sys, random

sys.path.insert(0, os.path.abspath("../novo/scripts"))
import time, torch, numpy as np
import torch.nn.functional as F
import pyarrow.parquet as pq
from eval_ofm_full import (
    ResidueSet,
    SymDualSpecV2Phys,
    DownstreamDeNovoDataProcessor,
    parse_unimod_tokens,
    norm_seq,
    H2O_MASS,
)

torch.set_grad_enabled(False)
torch.set_num_threads(8)
rs = ResidueSet(
    residue_masses=torch.load(
        "../weight/fm/instanovo-fm-v0.1.0.ckpt", map_location="cpu", weights_only=False
    )["residues"],
    residue_remapping={"I": "L"},
)
m = SymDualSpecV2Phys(residue_set=rs, use_bf16=False).eval()
proc = DownstreamDeNovoDataProcessor(
    residue_set=rs,
    n_peaks=200,
    min_mz=50.0,
    max_mz=2500.0,
    min_intensity=1e-6,
    remove_precursor_tol=2.0,
    use_spectrum_utils=False,
    normalize_mz=True,
    peak_ordering="sorted",
    annotated=False,
    return_str=False,
    reverse_peptide=True,
    add_eos=False,
)

from eval_ofm_full import Metrics


def load_ema(step):
    path = f"checkpoints/sym_dual_spec_1dec_v2phys_np200_fp16_full/model_ema_step{step}.ckpt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["step"] == step and not ck["args"]["no_coord"]
    m.load_state_dict(ck["model"], strict=True)


def batch(rows):
    ba = proc.collate_fn([proc.process_row(dict(r)) for r in rows])
    pr = ba["precursors"]
    pr[:, 1].clamp_(1.0, 10.0)
    return (
        ba["spectra"],
        pr,
        [list(rs.encode(parse_unimod_tokens(r["sequence"]))) for r in rows],
    )


def prepare(xs):
    return torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x, dtype=torch.long) for x in xs], batch_first=True
    )


from eval_ofm_full import (
    DualStreamKnapsackBeamSearchDecoder,
    Knapsack,
    CARBON_MASS_DELTA,
)
from collections import Counter

load_ema(18000)
kn = Knapsack.from_file("../knapsack_fm_v0.1.0")
dec = DualStreamKnapsackBeamSearchDecoder(m, kn)


import math
from eval_ofm_full import _apply_one_side_pk
from collections import defaultdict
from functools import lru_cache

m.use_coord = False
V = len(rs)
mass = dec.residue_masses.numpy()
tm = set(dec.terminal_residue_indices.tolist())
metric = Metrics(rs)
D = m.dim_model
H = m.shared_layers[0].self_attn.num_heads
layers = m.shared_layers
modes = ["best", "reserve", "support", "anchors"]


def head(x, h):
    return x.reshape(len(x), -1, h, x.size(-1) // h).transpose(1, 2)


def kv(att, x):
    k, v = F.linear(x, att.in_proj_weight[D:], att.in_proj_bias[D:]).chunk(2, -1)
    return (head(k, att.num_heads).contiguous(), head(v, att.num_heads).contiguous())


def cross(a, x, kvp, ix, mask=None):
    q = head(F.linear(x, a.in_proj_weight[:D], a.in_proj_bias[:D]), a.num_heads)
    k, v = kvp
    z = F.scaled_dot_product_attention(
        q, k.index_select(0, ix), v.index_select(0, ix), attn_mask=mask
    )
    return a.out_proj(z.transpose(1, 2).reshape_as(x))


def seqstr(x):
    return "".join(rs.index_to_residue[t] for t in x)


class Online:
    def __init__(self, sp, pr):
        self.pr = pr
        self.me = me = m.encode_memories(sp, pr, None)
        self.B = len(pr)
        self.mp = pr[:, 0] - H2O_MASS
        # Precompute attention keys and values once for both views.
        self.ca = []
        self.na = []
        self.mask = ~F.pad(me["x_mask"], (1, 0), value=False)[:, None, None, :]
        ms = m.spec_encoder.peak_encoder.encode_mass(pr[:, None, [0]])
        xs = []
        for d in ["c", "n"]:
            ch = getattr(m, d + "_charge_encoder")
            pre = (
                ms
                + ch((pr[:, 1].long() - 1).clamp(0, ch.num_embeddings - 1))[:, None, :]
            )
            xs.append(torch.cat((pre, me["x_" + d + "_mem"]), 1))
        xx = torch.cat(xs)
        for layer in layers:
            self.ca.append(kv(layer.multihead_attn, xx))
        for blk in m.shared_nar_blocks:
            self.na.append(kv(blk.xattn, blk.norm_kv(me["h_nar"])))
        self.ids = {}
        self.lp = {}
        self.buf = torch.zeros((self.B * 260, len(layers), 2, D))

    def embed(self, d, t):
        ae = getattr(m, d + "_aa_embed")
        em = ae(t) + m.direction_embed.weight[int(d == "n")].view(1, 1, -1)
        return em

    def embed_mass(self, d, em, pm, ix):
        enc = getattr(m, d + "_mass_enc")
        proj = getattr(m, d + "_mass_proj")
        rem = (self.mp[ix, None] - pm).clamp(min=0.0)
        return em + proj(torch.cat([enc(pm.unsqueeze(-1)), enc(rem.unsqueeze(-1))], -1))

    def predict(self, keys):
        # All children are generated from visited parents. No target is passed to this function.
        new = sorted({k for k in keys if k not in self.ids})
        if not new:
            return
        ix = torch.tensor([b for b, d, t in new])
        side = torch.tensor([int(d == "n") for b, d, t in new])
        pos = torch.tensor([len(t) for b, d, t in new])
        n = len(ix)
        ix2 = ix + side * self.B
        maxl = int(pos.max())
        path = torch.zeros(n, maxl, dtype=torch.long)
        for i, (b, d, t) in enumerate(new):
            if t:
                path[i, : len(t)] = torch.tensor(
                    [self.ids[(b, d, t[:l])] for l in range(len(t))]
                )
        tok = prepare([[m.sos_idx] + list(t) for b, d, t in new])
        pm = m.res_masses[tok].cumsum(1)[torch.arange(n), pos, None]
        x = torch.empty(n, 1, D)
        for j, d in enumerate("cn"):
            f = side == j
            if f.any():
                x[f] = self.embed_mass(
                    d, self.embed(d, tok[f, pos[f]][:, None]), pm[f], ix[f]
                )
        x += m.aa_pos_embed.pe[0, pos][:, None, :]
        # Current query attends all real history plus itself at the final slot.
        keep = torch.cat(
            [
                torch.arange(maxl)[None, :] < pos[:, None],
                torch.ones(n, 1, dtype=torch.bool),
            ],
            1,
        )[:, None, None, :]
        sm = self.mask[ix]
        off = len(self.ids)
        if off + n > len(self.buf):
            self.buf = torch.cat([self.buf, torch.zeros_like(self.buf)])
        for l, a in enumerate(layers):
            at = a.self_attn
            q, k, v = F.linear(a.norm1(x), at.in_proj_weight, at.in_proj_bias).chunk(
                3, -1
            )
            self.buf[off : off + n, l] = torch.cat((k, v), 1)
            old = self.buf[path, l]
            ka = head(torch.cat([old[:, :, 0], k], 1), H)
            va = head(torch.cat([old[:, :, 1], v], 1), H)
            z = F.scaled_dot_product_attention(head(q, H), ka, va, attn_mask=keep)
            x = x + at.out_proj(z.transpose(1, 2).reshape_as(x))
            x = x + cross(a.multihead_attn, a.norm2(x), self.ca[l], ix2, sm)
            x = x + a.linear2(a.activation(a.linear1(a.norm3(x))))
            j = l - len(layers) + len(self.na)
            if j >= 0:
                blk = m.shared_nar_blocks[j]
                x = x + cross(blk.xattn, blk.norm_q(x), self.na[j], ix)
                x = x + blk.ffn(blk.norm_ffn(x))
        x = m.shared_final_norm(x)
        probs = torch.empty(n, V)
        for j, d in enumerate("cn"):
            f = side == j
            if not f.any():
                continue
            bi = ix[f]
            logits = getattr(m, d + "_head")(x[f])
            mem = {k: self.me[k][bi] for k in ("mz_da", "r_k", "pad_mask")}
            probs[f] = _apply_one_side_pk(m, d, logits, pm[f], self.pr[bi], mem)[
                :, 0
            ].log_softmax(-1)
        assert torch.isfinite(probs).all()
        for i, k in enumerate(new):
            self.ids[k] = off + i
            self.lp[k] = probs[i].numpy()

    def check(self):
        # Compare to the unmodified model on two arbitrary prefixes and on the empty history.
        ts = [(), tuple(rs.encode(["G"])), tuple(rs.encode(["G", "A"]))]
        for t in ts:
            self.predict([(b, d, t) for b in range(self.B) for d in "cn"])
        pr = self.pr
        me = self.me
        x = torch.tensor([ts[-1]] * len(pr))
        ma = F.pad(m.res_masses[x].cumsum(1), (1, 0))

        def h(d):
            return m.forward_stream_states(
                d,
                me["x_" + d + "_mem"],
                me["x_mask"],
                me["h_nar"],
                me["nar_mask"],
                x,
                pr,
                add_bos=True,
            )

        lc, ln = m._run_meeting(
            h("c"), h("n"), pr[:, 0, None] - H2O_MASS - 2 * ma, ma, ma, pr, me
        )
        diff = max(
            np.max(np.abs(logits.log_softmax(-1)[b, i].numpy() - self.lp[b, d, t]))
            for d, logits in zip("cn", [lc, ln])
            for i, t in enumerate(ts)
            for b in range(self.B)
        )
        print("Reference max logp difference", diff)
        assert diff < 0.002

    def score(self, keys):
        # Batched teacher forcing, using the exact same static cross attention.
        ret = {}
        pairs = sorted(set(keys), key=lambda k: len(k[1]))
        for i0 in range(0, len(pairs), 48):
            part = pairs[i0 : i0 + 48]
            bi = torch.tensor([b for b, t in part])
            t = prepare([list(t) for b, t in part])
            r = prepare([list(t[::-1]) for b, t in part])
            outs = []
            masses = []
            for j, (d, y) in enumerate(zip("cn", (r, t))):
                feed = F.pad(y, (1, 0), value=m.sos_idx)[:, :-1]
                pm = m.res_masses[feed].cumsum(1)
                masses.append(pm)
                x = m.aa_pos_embed(self.embed_mass(d, self.embed(d, feed), pm, bi))
                sm = self.mask[bi]
                ix = bi + self.B * j
                for l, a in enumerate(layers):
                    at = a.self_attn
                    q, k, v = F.linear(
                        a.norm1(x), at.in_proj_weight, at.in_proj_bias
                    ).chunk(3, -1)
                    z = F.scaled_dot_product_attention(
                        head(q, H), head(k, H), head(v, H), is_causal=True
                    )
                    x = x + at.out_proj(z.transpose(1, 2).reshape_as(x))
                    x = x + cross(a.multihead_attn, a.norm2(x), self.ca[l], ix, sm)
                    x = x + a.linear2(a.activation(a.linear1(a.norm3(x))))
                    u = l - len(layers) + len(self.na)
                    if u >= 0:
                        blk = m.shared_nar_blocks[u]
                        x = x + cross(blk.xattn, blk.norm_q(x), self.na[u], bi)
                        x = x + blk.ffn(blk.norm_ffn(x))
                outs.append(getattr(m, d + "_head")(m.shared_final_norm(x)))
            mem = {k: self.me[k][bi] for k in ("mz_da", "r_k", "pad_mask")}
            ls = m._apply_phys_kernel(*outs, *masses, self.pr[bi], mem)
            scores = [
                (z.log_softmax(-1).gather(2, y[:, :, None]).squeeze(-1) * (y != 0)).sum(
                    1
                )
                for z, y in zip(ls, (r, t))
            ]
            for key, s in zip(part, ((scores[0] + scores[1]) / 2).tolist()):
                ret[key] = s
        return ret


def run(rows, check):
    sp, pr, gold = batch(rows)
    B = len(pr)
    net = Online(sp, pr)
    if check:
        net.check()
    base = pr[:, 0].double().numpy() - H2O_MASS
    tol = pr[:, 0].double().numpy() * 5e-5
    active = {(b, z): {((), ()): 0.0} for b in range(B) for z in modes}
    done = defaultdict(dict)
    counts = Counter()
    trace = defaultdict(list)

    @lru_cache(None)
    def wt(t):
        return sum(mass[k] for k in t)

    def closed(b, rem):
        return abs(rem) < tol[b] or abs(rem - CARBON_MASS_DELTA) < tol[b]

    def masks(items):
        if not items:
            return []
        rem = torch.tensor([r for b, r, n in items], dtype=torch.double)
        delta = torch.tensor([tol[b] for b, r, n in items], dtype=torch.double)
        valid = dec._valid_branch_mask(
            rem, delta, torch.tensor([n for b, r, n in items]), 1
        )
        valid[:, [dec.pad_idx, dec.sos_idx, dec.eos_idx]] = False
        valid[:, dec.suppressed_residue_indices] = False
        return valid.numpy()

    for step in range(41):
        states = {}
        for (b, z), paths in list(active.items()):
            stop = done[b, z]
            if (
                len(stop) >= 5
                and max(paths.values()) <= sorted(stop.values(), reverse=True)[4]
            ):
                del active[b, z]
                continue
            for (c, n), val in list(paths.items()):
                rem = base[b] - wt(c) - wt(n)
                if closed(b, rem):
                    t = n + c[::-1]
                    if t:
                        stop[t] = max(stop.get(t, -math.inf), val)
                    del paths[c, n]
                elif step < 40:
                    states[b, c, n] = rem
            if not paths:
                del active[b, z]
        if not states or step == 40:
            break
        net.predict([(b, d, t) for b, c, n in states for d, t in zip("cn", (c, n))])
        valid = masks([(b, r, not n) for (b, c, n), r in states.items()])
        todo = []
        options = {}
        for (key, rem), v in zip(states.items(), valid):
            b, c, n = key
            pools = []
            for j, (d, t) in enumerate(zip("cn", (c, n))):
                lp = net.lp[b, d, t]
                good = [
                    a
                    for a in np.flatnonzero(v).tolist()
                    if a not in tm or (j == 1 and not n)
                ]
                pools.append(sorted(good, key=lp.__getitem__, reverse=True)[:6])

            def top(d, t, p):
                return net.lp[b, d, t][p[0]] if p else -math.inf

            chosen = int(top("n", n, pools[1]) > top("c", c, pools[0]))
            p = pools[1 - chosen]
            if p and (c, n) in active.get((b, "support"), {}):
                ot = p[0]
                todo.append((key, (b, rem - mass[ot], not n and chosen == 1), ot))
            options[key] = (pools, chosen)
        look = {}
        for (key, _, ot), v in zip(todo, masks([e[1] for e in todo])):
            look[key] = (ot, v)
        for (b, z), paths in active.items():
            counts[z] += len(paths)
            pool = []
            backup = []
            edges = [[], []]
            for (c, n), s in paths.items():
                key = (b, c, n)
                pp, chosen = options[key]
                for j, (d, t) in enumerate(zip("cn", (c, n))):
                    alt = j != chosen
                    if alt and z not in ("anchors", "reserve"):
                        continue
                    for a in pp[j]:
                        ns = s + float(net.lp[b, d, t][a])
                        nk = (c + (a,), n) if j == 0 else (c, n + (a,))
                        rank = ns
                        if z == "support" and key in look:
                            ot, valid2 = look[key]
                            possible = (
                                (ot == a)
                                if closed(b, states[key] - mass[a])
                                else valid2[a]
                            )
                            if not possible:
                                op = (
                                    net.lp[b, "c", c][ot]
                                    if j
                                    else net.lp[b, "n", n][ot]
                                )
                                rank += math.log(1.0 - 0.9 * math.exp(op))
                        item = (rank, ns, nk)
                        if z == "anchors" and not nk[1 - j]:
                            edges[j].append(item)
                        if not alt:
                            pool.append(item)
                        elif z == "reserve":
                            backup.append(item)
                            break

            def ordered(items):
                return sorted(items, reverse=True)

            main = ordered(pool)
            if z == "reserve":
                main = main[:4] + ordered(backup) + main[4:]
            if z == "anchors":
                main = [max(k) for k in edges if k] + main
            result = {}
            for _, s, k in main:
                if k not in result:
                    result[k] = s
                if len(result) == 5:
                    break
            active[b, z] = result
            # Evaluation only. Gold cannot affect beam, scores, masks, limits or choice.
            g = tuple(gold[b])
            alive = any(
                g[: len(n)] == n
                and g[::-1][: len(c)] == c
                and len(c) + len(n) <= len(g)
                for c, n in result
            )
            trace[b, z].append(alive or g in done[b, z])
        active = {k: v for k, v in active.items() if v}
    finalists = {
        k: sorted(pool, key=pool.__getitem__, reverse=True)[:5]
        for k, pool in done.items()
    }
    keys = [(b, t) for (b, z), pool in finalists.items() for t in pool]
    scores = net.score(keys)
    if check and keys:
        sel = keys[:4]
        idx = torch.tensor([b for b, t in sel])
        ref = m.score_pure_directions(
            [seqstr(t) for b, t in sel],
            pr[idx],
            {k: (v[idx] if torch.is_tensor(v) else v) for k, v in net.me.items()},
        )
        diff = max(abs(scores[key] - (x + y) / 2) for key, x, y in zip(sel, *ref))
        print("Rerank max abs difference", diff)
        assert diff < 0.005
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
        for z in modes:
            pool = finalists[b, z]
            w = max(pool, key=lambda t: scores[b, t], default=())
            alive = trace[b, z]
            record[z] = [
                match(pool[0]) if pool else 0,
                match(w),
                int(any(match(t) for t in pool)),
                int(not pool),
                int(tuple(g) in pool),
                int(len(alive) >= len(g) // 2 and alive[len(g) // 2 - 1]),
                len(pool),
            ]
        out.append(record)
    return out, counts


def report(name, records, counts):
    print(
        "DATA",
        name,
        "n",
        len(records),
        "metrics: native,rerank,oracle,empty,exact_oracle,halfway_exact,num_final; wins/losses per metric vs best; states",
    )
    base = np.array([r["best"] for r in records])
    for z in modes:
        v = np.array([r[z] for r in records])
        print(
            z,
            v.sum(0).tolist(),
            (v > base).sum(0).tolist(),
            (v < base).sum(0).tolist(),
            counts[z],
        )


def data(name, N, seed):
    if name == "val":
        tab = pq.read_table(
            "../data/test/hcfm_human_peptide811/val-00000.parquet",
            columns=[
                "sequence",
                "mz_array",
                "intensity_array",
                "precursor_mz",
                "precursor_charge",
            ],
        )
        # Skip rows used by the first 240 batches during checkpoint selection.
        ids = random.Random(seed).sample(range(20000, len(tab)), N)
    else:
        tab = pq.read_table(
            "../InstaNovo-PepPr/data/nine_species/nine_locked_10k.parquet",
            filters=[("species", "=", name)],
        )
        excluded = set(random.Random(417).sample(range(len(tab)), 192)) | set(
            random.Random(303).sample(range(len(tab)), 768)
        )
        ids = random.Random(seed).sample(
            [j for j in range(1000, len(tab)) if j not in excluded], N
        )
    rows = tab.take(ids).to_pylist()
    if name != "val":
        for row in rows:
            row["sequence"] = norm_seq(row["sequence"])
    return rows


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=8311)
    ap.add_argument("--sets", nargs="+", default=["val", "bacillus_subtilis"])
    args = ap.parse_args()
    t0 = time.time()
    print(args)
    for name in args.sets:
        rows = data(name, args.n, args.seed)
        records = []
        cnt = Counter()
        for i in range(0, len(rows), args.bs):
            rec, c = run(rows[i : i + args.bs], i == 0)
            records += rec
            cnt.update(c)
            print(name, len(records), "elapsed", round(time.time() - t0, 2))
            if i == 0 or len(records) == len(rows):
                report(name, records, cnt)
