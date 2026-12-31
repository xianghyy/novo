"""Build the single-decoder keepNAR/noCoord variant without training or averaging.
The original v1fix and v2phys checkpoints remain untouched.
"""

from shared import *

FILE = OUT / "v2phys_keepNAR_noCoord_mkb180k_transfer.ckpt"


def create():
    return SymDualSpecV2Phys(
        residue_set=rs,
        decoder_mode="shared",
        use_bf16=False,
        use_nar=True,
        use_coord=False,
        use_phys_kernel=True,
    ).eval()


def load_transfer():
    obj = torch.load(FILE, map_location="cpu", weights_only=False)
    m = create()
    m.load_state_dict(obj["model"], strict=True)
    assert m.meeting is None and m.use_nar
    return m.to(D)


def build():
    assert D == "cpu", "Build on CPU with CUDA_VISIBLE_DEVICES empty"
    base = model("mk1")
    kernel = model("hc2").phys_kernel
    m = create()
    sd = {
        k: v
        for k, v in base.state_dict().items()
        if not k.startswith(("meeting.", "phys_kernel."))
    }
    sd.update({"phys_kernel." + k: v for k, v in kernel.state_dict().items()})
    m.load_state_dict(sd, strict=True)
    assert m.meeting is None and not any(k.startswith("meeting.") for k in sd)
    assert sum(p.numel() for p in m.phys_kernel.parameters()) == 32
    print(
        "all",
        sum(p.numel() for p in m.parameters()),
        "NAR",
        sum(
            p.numel()
            for k, p in m.named_parameters()
            if k.startswith(("nar_canvas.", "shared_nar_blocks."))
        ),
        "physics",
        sum(p.numel() for p in m.phys_kernel.parameters()),
    )
    assert not FILE.exists(), "Already built. Use the load_transfer function."
    torch.save(
        dict(
            model=m.state_dict(),
            sources=dict(trunk="mk1_step180000", phys_kernel="hc2_step18000"),
            args=dict(
                n_peaks=200,
                decoder_mode="shared",
                use_coord=False,
                use_nar=True,
                use_phys_kernel=True,
            ),
        ),
        FILE,
    )
    m2 = load_transfer()
    assert all(
        torch.equal(x, y)
        for x, y in zip(m.state_dict().values(), m2.state_dict().values())
    )
    # New and old networks should have identical raw logits, up to numerical noise.
    sub = read_data("dev")
    d = {k: v[:5] for k, v in sub.items()}
    a, b = extract(m2, d), extract(base, d)
    err = max(float((x[1] - y[1]).abs().max()) for x, y in zip(a, b))
    print("reloaded", FILE.name, "raw logit max delta", err)
    assert err < 1e-5


if __name__ == "__main__":
    build()
