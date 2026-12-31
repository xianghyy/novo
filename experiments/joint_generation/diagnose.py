"""Localize failures using labeled development data only. No test-label feature enters decoding."""

from policy import *
from audit import get
from collections import Counter


def evidence(data, i):
    seq = data["y"][i]
    prefix = np.cumsum(R[seq])[:-1]
    x = data["sp"][i, :, 0].numpy() * 2500
    x = x[x > 0]
    charge = int(data["pr"][i, 1])
    if not len(prefix) or not len(x):
        return 0.0
    b = prefix
    y = R[seq].sum() + H2O_MASS - prefix
    z = [1, 2] if charge > 1 else [1]
    ions = np.stack([a / k + 1.007276 for a in (b, y) for k in z])
    match = np.abs(ions[:, :, None] - x) < 0.02
    return match.any((0, 2)).mean()


def report(data, stats, k="dev"):
    labels = []
    for i, s in enumerate(data["species"]):
        if s == "hcval":
            labels.append([])
            continue
        y = data["y"][i]
        ev = evidence(data, i)
        ne = len(y)
        z = min(4, int(data["pr"][i, 1]))
        row = [
            "all",
            s,
            "len"
            + (
                "6-10"
                if ne <= 10
                else "11-15" if ne <= 15 else "16-20" if ne <= 20 else "21+"
            ),
            "z" + str(z),
            "ev"
            + (
                "<.50"
                if ev < 0.5
                else "<.80" if ev < 0.8 else "<.95" if ev < 0.95 else ">=.95"
            ),
            "mod" + str("[" in data["seq"][i]),
        ]
        labels.append(row)
    for val in sorted({a for row in labels for a in row}):
        members = [i for i, row in enumerate(labels) if val in row]
        print(
            val,
            len(members),
            {n: sum(stats[n][i]["best"] for i in members) for n in stats},
        )


def main():
    data = read_data("dev")
    report(data, {k: get("dev", "stat_" + k) for k in ["hc2", "hc1", "mk1", "adapt"]})
    for k in ["hc2", "mk1", "adapt"]:
        f = get("dev", k)
        for j, side in enumerate(["C", "N"]):
            rows = []
            for i, s in enumerate(data["species"]):
                if s == "hcval":
                    continue
                y = data["y"][i] if j else data["y"][i][::-1]
                lp = f[i][0][j].log_softmax(-1).numpy()
                for t, r in enumerate(y):
                    rows.append(
                        (t, np.argmax(lp[t]) == r, -lp[t, r], np.exp(lp[t].max()))
                    )
            print(
                k,
                side,
                [
                    (
                        a,
                        b,
                        *[
                            round(float(x), 4)
                            for x in np.mean([q[1:] for q in rows if a <= q[0] <= b], 0)
                        ],
                    )
                    for a, b in [(0, 0), (1, 3), (4, 7), (8, 11), (12, 70)]
                ],
            )


if __name__ == "__main__":
    main()
