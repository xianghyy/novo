"""Verify the isolated one-stream calls against original logits at causal prefixes."""

from direct import *
from rollout import directional
from policy import H2O_MASS


@torch.inference_mode()
def verify():
    m = restore("transfer").eval()
    ds = read_data("dev")
    idx = np.arange(390, 900, 15)
    sp, pr = ds["sp"][idx].to(D), ds["pr"][idx].to(D)
    ctx = m.encode_memories(sp, pr, None)
    errs = []
    for d in [0, 1]:
        for t in [0, 1, 4]:
            seq = torch.tensor(
                [y[:t] if d else y[::-1][:t] for i in idx for y in [ds["y"][i]]],
                device=D,
                dtype=torch.long,
            )
            mass = m.res_masses[seq].sum(1)
            lens = torch.full_like(mass, t, dtype=torch.long)
            z = torch.zeros_like(lens)
            r = torch.zeros_like(mass)
            y = seq if t else None
            args = (
                None if d else y,
                z if d else lens,
                y if d else None,
                lens if d else z,
                pr[:, 0] - H2O_MASS - mass,
                pr,
                ctx,
                r if d else mass,
                mass if d else r,
            )
            expected = m.score_dual_step(*args)[d]
            actual = directional(m, d, *args)[d]
            errs.append(float((expected - actual).abs().max()))
    print("one stream, max deviations", errs)
    assert max(errs) < 1e-4


if __name__ == "__main__":
    verify()
