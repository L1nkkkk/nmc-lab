from rewrap import *
import pandas as pd


def run():
    rows = []
    src = pd.read_csv("raw/rewrap_pairs.csv")
    for pp in sorted(Path("streams").glob("*-L-*.s10")):
        n, _, r, _ = pp.stem.split("-")
        raw = pp.read_bytes()
        d0 = parse(raw)[2]
        a = d0["scale"].shape[1] - 8
        nz = np.maximum(d0["sf1"], d0["sf2"]) > 1e-6
        for seed in [17, 43]:
            branch = src[
                (src.asset == n) & (src.rate == int(r)) & (src.seed == seed)
            ].iloc[0]
            for mode in ["D", "DS"]:
                d = parse(Path(f"streams/{n}-{mode}-{r}-{seed}.s10").read_bytes())[2]
                w = {k: v for k, v in d.items() if k.startswith("h")}
                for label, mask in [
                    ("nonconstant", nz),
                    ("position", np.arange(a + 8) < a),
                    ("pbr", (np.arange(a + 8) >= a) & nz),
                ]:
                    w["select"] = mask.astype("u1")
                    coded = [encode(raw, w, zig) for zig in [0, 1]]
                    b = min(coded, key=len)
                    assert restore(b) == raw
                    if n in ["plate", "rock"] and seed == 17 and r == "1":
                        Path(f"rewrap/{n}-{mode}-{r}-{seed}-{label}.rx.gz").write_bytes(
                            b
                        )
                    rows.append(
                        dict(
                            asset=n,
                            rate=int(r),
                            seed=seed,
                            mode=mode,
                            test=label,
                            include="".join(str(int(i)) for i in mask),
                            all_B=branch[mode],
                            L_B=branch.L,
                            selected_B=len(b),
                            delta_L=len(b) - branch.L,
                            delta_all=len(b) - branch[mode],
                            ok=branch.ok,
                        )
                    )
    x = pd.DataFrame(rows)
    x.to_csv("raw/selection.csv", index=False)
    print(x.groupby(["mode", "test"])[["delta_L", "delta_all"]].mean().round(1))
    print("Wins vs L", x[x.delta_L < 0].shape[0])
    print(
        x[(x.asset == "rock") & (x.seed == 17) & (x.rate == 1)].to_string(index=False)
    )


if __name__ == "__main__":
    run()
