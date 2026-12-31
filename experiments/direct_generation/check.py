"""Check one-slot frontier against the original code; cache teacher-forced diagnostics."""

from direct import *
from rollout import search


@torch.inference_mode()
def main():
    m = restore("transfer").eval()
    r = Reach()
    ds = read_data("dev")
    ids = np.arange(0, 900, 25)
    sp, pr = ds["sp"][ids].to(D), ds["pr"][ids].to(D)
    x = live(m, sp, pr, r, "best")
    y, count = search(m, sp, pr, r, "greedy")
    assert x == y
    print("width1 equivalence", len(x), sum(count))
    for pol in ("beam2", "look2"):
        z, num = search(m, sp, pr, r, pol)
        assert len(z) == len(y) and (np.array(num) <= 79).all()
        print("smoke", pol, len(z), sum(num))
    data = torch.load(DEST, map_location="cpu", weights_only=False)
    cache = extract(m, data, 48)
    torch.save(cache, BASE / "transfer_diag.pt")
    print("diagnostic cache", len(cache))


if __name__ == "__main__":
    main()
