"""Exact marginalization of the probability of emitting a labeled peptide
over all legal LEFT/RIGHT orders for a no-coordinator, two-causal-stream decoder.
The pilot uses an unconstrained AA/EOS distribution and a soft end gate in training.
"""

import torch
import torch.nn.functional as F
import itertools


def log_mass(truth, conf, length, temp=0.25):
    # truth,conf: B x 2 x maximum number of residues. C first, N second.
    # Unused positions for shorter peptides must hold finite arbitrary values.
    B, _, L = truth.shape
    if temp <= 0:
        raise ValueError("temperature must be positive")
    v = truth.new_zeros((B, L + 1))
    for t in reversed(range(L)):
        # i=C-consumed, j=t-i=N-consumed. A C step increments i.
        a = truth[:, 0, : t + 1]
        b = truth[:, 1, : t + 1].flip(1)
        margin = (conf[:, 0, : t + 1] - conf[:, 1, : t + 1].flip(1)) / temp
        c = a + v[:, 1:] + F.logsigmoid(margin)
        n = b + v[:, :-1] + F.logsigmoid(-margin)
        v = torch.where(length[:, None] > t, torch.logaddexp(c, n), 0.0)
    return v[:, 0]


def order_loss(logits, targets, ends, aa_mask):
    # One fixed-length emission event, no extra per-end EOS at an interior meet.
    lp = F.log_softmax(logits, dim=-1)[:, :, :-1]
    prob = lp.gather(-1, targets[:, :, :-1, None]).squeeze(-1)
    conf = lp.masked_fill(~aa_mask, -torch.inf).amax(-1)
    return -log_mass(prob, conf, ends).sum() / ends.sum()


def verify():
    torch.manual_seed(981)
    x = torch.randn(7, 2, 7, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    ref = []
    for l in range(1, 8):
        paths = []
        for bits in itertools.product(range(2), repeat=l):
            pos = [0, 0]
            z = 0
            for d in bits:
                g = torch.stack([y[l - 1, j, pos[j]] for j in range(2)]) / 0.25
                z = z + x[l - 1, d, pos[d]] + torch.log_softmax(g, 0)[d]
                pos[d] += 1
            paths.append(z)
        ref.append(torch.logsumexp(torch.stack(paths), 0))
    a = torch.stack(ref)
    b = log_mass(x, y, torch.arange(1, 8))
    ga = torch.autograd.grad(a.sum(), (x, y))
    gb = torch.autograd.grad(b.sum(), (x, y))
    errs = [float((c - d).abs().max().detach()) for c, d in zip([a, *ga], [b, *gb])]
    assert max(errs) < 1e-10
    print("254 enumerated orders, value/truth_grad/gate_grad max abs error", errs)


if __name__ == "__main__":
    verify()
