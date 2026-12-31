"""Exploratory width and terminal-symbol sensitivity checks after the main plan."""

from score import *
from policy import TERM


def main():
    ds = torch.load(DEST, weights_only=False, map_location="cpu")
    species = np.array(ds["species"])
    leny = np.array(list(map(len, ds["y"])))
    terminal = np.array([TERM[y].any() for y in ds["y"]])
    stats = {}
    jobs = ["c", "n", "best", "c2", "n2", "beam2"]
    for tag in jobs:
        r = torch.load(BASE / f"panel.transfer.{tag}.pt", weights_only=False)
        stats[tag] = evaluate(ds, r["pred"])
    res = {}
    nine = species != "HC"
    groups = dict(
        nine=nine,
        HCFM=~nine,
        no_terminal=nine & ~terminal,
        short=nine & (leny <= 12),
        medium=nine & (leny > 12) & (leny <= 17),
        long=nine & (leny >= 18),
    )
    for name, q in groups.items():
        hit = {k: r["pep"][q] for k, r in stats.items()}
        d = dict(
            n=int(q.sum()),
            with_terminal=int(terminal[q].sum()),
            correct={k: int(z.sum()) for k, z in hit.items()},
        )
        for t in ["best", "beam2"]:
            for j in ["c2", "n2"]:
                d[t + " vs " + j] = paired(hit[t], hit[j], species[q])
        d["strict_deltas_pp"] = {
            j: round(
                100
                * float(
                    stats["best"]["strict"][q].mean() - stats[j]["strict"][q].mean()
                ),
                3,
            )
            for j in ["c2", "n2"]
        }
        print(name, d)
        res[name] = d
    met = Metrics(rs, isotope_error_range=(0, 1))
    res["metric"] = {
        "cumulative": met.cum_mass_threshold,
        "individual": met.ind_mass_threshold,
    }
    Path(__file__).with_name("sensitivity.json").write_text(
        json.dumps(res, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
