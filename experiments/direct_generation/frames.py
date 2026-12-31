"""Get frame posterior for development only. No partial peptide goes to the NAR."""

from panel import *
from adapt import restore


@torch.inference_mode()
def collect_frames(tag):
    m = restore(tag)
    ds = read_data("dev")
    val = []
    for i in range(0, len(ds["sp"]), 48):
        x = ds["sp"][i : i + 48].to(D)
        p = ds["pr"][i : i + 48].to(D)
        val.append(m.encode_memories(x, p, None)["nar_ctc_logits"].float().cpu())
    f = torch.cat(val)
    assert f.shape[1:] == (40, len(rs)) and torch.isfinite(f).all()
    print(tag, tuple(f.shape), D, flush=True)
    torch.save(f, BASE / (tag + "_dev_ctc.pt"))


if __name__ == "__main__":
    for tag in ("mk1", "hc2"):
        collect_frames(tag)
