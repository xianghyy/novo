"""Sanity checks for the common evaluation set and execution path."""

from policy import *
from audit import get


def main():
    data = read_data("confirm")
    dev = read_data("dev")

    def keys(d):
        return set((s, backbone(y)) for s, y in zip(d["species"], d["seq"]))

    assert not (keys(data) & keys(dev))
    assert len(keys(data)) == len(data["y"])
    flag = np.array(data["species"]) != "hcval"
    train = read_data("mini")
    assert not (
        set(map(backbone, train["seq"])) & set(map(backbone, dev["seq"] + data["seq"]))
    )
    print(
        "unique across species, nine",
        len(set(backbone(y) for y, i in zip(data["seq"], flag) if i)),
        "of",
        flag.sum(),
    )
    print(
        "development / confirmation cross-species backbone overlap",
        len(set(map(backbone, dev["seq"])) & set(map(backbone, data["seq"]))),
    )
    print("nine spectra with zero precursor", int((data["pr"][flag, 0] <= 0).sum()))
    reach = Reach()
    a = get("confirm", "hc2")
    b = get("confirm", "mk1")
    combined = [(raw + pk - base,) for (pk, base), (_, raw) in zip(a, b)]
    for tag, cache in [
        ("hc2", a),
        ("mk1", b),
        ("transfer", combined),
        ("adapt", get("confirm", "adapt")),
        ("spectrum", get("confirm", "spectrum")),
    ]:
        for pol in ["best", "best12", "pair", "pair12"] if tag == "hc2" else ["best"]:
            hit = replay(data, cache, reach, pol)
            direct = (
                get("confirm_b1", tag + "." + pol)
                if (OUT / f"{tag}.{pol}_confirm_b1.pt").exists()
                else None
            )
            if direct:
                exact = np.array([asstr(y) == x for y, x in zip(data["y"], direct)])
                print(
                    tag,
                    pol,
                    "strict replay / free / disagreement",
                    int(hit[flag].sum()),
                    int(exact[flag].sum()),
                    int((hit[flag] != exact[flag]).sum()),
                )
                assert (hit[flag] != exact[flag]).mean() < 0.01
            else:
                print(tag, pol, "replay only", int(hit[flag].sum()))


if __name__ == "__main__":
    main()
