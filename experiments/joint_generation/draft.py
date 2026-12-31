"""Intervene on the NAR memory in the shared AR stream. Diagnostic, no supervised tuning."""

from policy import *
from audit import get
from transfer import load_transfer
from metrics_eval import paired


def main():
    data = read_data("confirm")
    model = load_transfer()
    reach = Reach()
    ix = np.array(data["species"]) != "hcval"
    assert model.use_nar and model.meeting is None
    a, b = get("confirm", "hc2"), get("confirm", "mk1")
    frames = [(raw + (pk - base),) for (pk, base), (_, raw) in zip(a, b)]
    ref = replay(data, frames, reach, "best")[ix]
    print("transfer reference from matched raw and kernel", int(ref.sum()))
    # Only the memory that feeds cross-attention is changed. The original spectrum is retained.
    # HCval 512 and each species 192 are divisible by the batch size of 32.
    for mode in ("same", "permute", "off"):

        def alter(block, inputs, outputs):
            h, ctc = outputs
            return (h.roll(1, 0) if mode == "permute" else h), ctc

        hook = model.nar_canvas.register_forward_hook(alter)
        model.use_nar = mode != "off"
        cache = extract(model, data)
        hook.remove()
        pred = replay(data, cache, reach, "best")[ix]
        print(mode, "exact", int(pred.sum()), "vs reference", paired(pred, ref))
        if mode == "same":
            assert (ref != pred).sum() < 4
            ref = pred


if __name__ == "__main__":
    main()
