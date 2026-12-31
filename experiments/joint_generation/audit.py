from lattice import *


def get(s, kind):
    return torch.load(OUT / (kind + "_" + s + ".pt"), weights_only=False)


def main():
    for ds in ["mini", "dev", "confirm"]:
        d = read_data(ds)
        print(
            ds,
            "precursors <=0",
            int((d["pr"][:, 0] <= 0).sum()),
            "empty spectra",
            int((d["sp"][:, :, 1].sum(1) == 0).sum()),
        )
    for s in ("dev", "confirm"):
        data = read_data(s)
        ov = get(s, "overlap")
        names = ["hc1", "hc2", "mk1"]
        stat = {k: get(s, "stat_" + k) for k in names}
        print(s)
        for name in ["hcval", "nine"]:
            pick = [
                i
                for i, g in enumerate(data["species"])
                if (g == "hcval") == (name == "hcval")
            ]
            hist = []
            for i in pick:
                p = float(data["pr"][i, 0])
                if p <= 0:
                    continue
                dm = p - H2O_MASS - R[data["y"][i]].sum()
                hist.append(min(abs(dm), abs(dm - CARBON_MASS_DELTA)) * 1e6 / p)
            print(
                name,
                "invalid",
                len(pick) - len(hist),
                "ppm quantiles50/90/95/99",
                np.round(np.quantile(hist, [0.5, 0.9, 0.95, 0.99]), 2),
            )
            for overlap in ["all", "clean", "seen"]:
                ids = [
                    i
                    for i in pick
                    if overlap == "all" or any(ov[i]) == (overlap == "seen")
                ]
                print(
                    name,
                    overlap,
                    len(ids),
                    {
                        k: [
                            sum(stat[k][i][key] for i in ids)
                            for key in [
                                "c",
                                "n",
                                "best",
                                "oracle1",
                                "oracle2",
                                "both_wrong",
                                "fail_gap>=7",
                            ]
                        ]
                        for k in names
                    },
                )
            for key in names:
                cache = get(s, key)
                ks = [rs.vocab.index(t) for t in ["K", "R"]]
                pr = np.array(
                    [float(cache[i][0][0, 0].softmax(-1)[ks].sum()) for i in pick]
                )
                ok = np.array([data["y"][i][-1] in ks for i in pick])
                print(
                    name,
                    key,
                    "KR",
                    np.round([pr.mean(), ok.mean(), np.mean(pr[ok] < 0.5)], 3),
                )


if __name__ == "__main__":
    main()
