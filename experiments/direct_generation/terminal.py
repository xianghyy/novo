"""Fairness check for standalone N-terminal modifications in the C-to-N stream."""

from score import *
from policy import TERM, R, H2O_MASS, close


def main():
    ds = torch.load(DEST, weights_only=False, map_location="cpu")
    sp = np.array(ds["species"])
    term = np.array([TERM[y].any() for y in ds["y"]])
    nine = sp != "HC"
    stats = {}
    jobs = ["best", "dualterm", "c2", "c2term", "n2"]
    for tag in jobs:
        raw = torch.load(BASE / f"panel.transfer.{tag}.pt", weights_only=False)
        r = stats[tag] = evaluate(ds, raw["pred"])
        if tag.endswith("term"):
            order = np.argsort(ds["pr"][:, 0].numpy(), kind="stable")
            r["states"] = np.array(raw["counts"])[np.argsort(order)]
            r["emit_term"] = np.zeros(len(sp), bool)
            for i, seq in enumerate(raw["pred"]):
                if not seq:
                    continue
                y = encode(seq)
                assert not TERM[y[1:]].any()
                r["emit_term"][i] = TERM[y[0]]
                p = float(ds["pr"][i, 0])
                assert close(p - H2O_MASS - R[y].sum(), p * 5.0e-5)
    out = {}
    for group, idx in [
        ("nine", nine),
        ("HCFM", ~nine),
        ("no_terminal", nine & ~term),
        ("terminal", nine & term),
    ]:
        d = {"n": int(idx.sum())}
        for tag, r in stats.items():
            u = r["pep"][idx]
            d[tag] = dict(
                correct=int(u.sum()),
                pep=round(100 * float(u.mean()), 3),
                empty=int((r["lp"][idx] == 0).sum()),
                exact=int(r["strict"][idx].sum()),
                aa=round(100 * float(r["aa"][idx].sum() / r["lt"][idx].sum()), 3),
            )
            if "states" in r:
                d[tag].update(
                    emit_term=int(r["emit_term"][idx].sum()),
                    states=int(r["states"][idx].sum()),
                )
        for t, j in [
            ("dualterm", "n2"),
            ("dualterm", "c2term"),
            ("dualterm", "best"),
            ("c2term", "c2"),
            ("best", "c2term"),
        ]:
            d[t + " vs " + j] = paired(
                stats[t]["pep"][idx], stats[j]["pep"][idx], sp[idx]
            )
        joint = stats["dualterm"]["pep"][idx]
        either = stats["c2term"]["pep"][idx] | stats["n2"]["pep"][idx]
        d["descriptive_union"] = dict(
            any_single=int(either.sum()),
            dual_only=int((joint & ~either).sum()),
            missed_by_dual=int((~joint & either).sum()),
        )
        out[group] = d
        if group in ("nine", "HCFM"):
            print(group, d)
    Path(__file__).with_name("terminal.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
