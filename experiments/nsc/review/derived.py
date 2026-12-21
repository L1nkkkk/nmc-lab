"""Freeze the pairings used in the review. No model imports."""

import pandas as pd, numpy as np
from pathlib import Path

folder = Path("res")


def data(name):
    return pd.read_csv(folder / (name + ".csv"))


b = data("hybrid")
w = data("weld")
assert len(b) == 104 and len(w) == 63
p = w.merge(
    b, on=["asset", "name", "bits", "seed", "method"], suffixes=["", "_old"], validate="one_to_one"
)
p["overhead"] = p.gzip_B - p.gzip_B_old
p.to_csv(folder / "weld_pairs.csv", index=False)
assert p.ok_old.sum() == 0 and p.ok.sum() == 33
print(
    p.groupby("asset").agg(
        {"ok": ["sum", "size"], "overhead": ["min", "max"], "newdeg": "max", "p99": "median"}
    )
)
z = pd.concat([b[(b.method == "T") | (b.asset == "rock")], w])
assert z.name.is_unique
c = z[z.method == "HJ"].merge(
    z[z.method == "HG"],
    on=["asset", "bits", "seed"],
    suffixes=["_HJ", "_HG"],
    validate="one_to_one",
)
assert len(c) == 24
for key in ("p99", "gzip_B", "unseen_db"):
    c["delta_" + key] = c[key + "_HJ"] - c[key + "_HG"]
c.to_csv(folder / "conditional_pairs.csv", index=False)
print(c[["delta_p99", "delta_gzip_B", "delta_unseen_db"]].agg(["min", "mean", "max"]))
print(pd.crosstab(c.ok_HJ, c.ok_HG))
z[z.ok].sort_values("gzip_B").groupby(["asset", "method"]).head(1).to_csv(
    folder / "smallest_observed.csv", index=False
)
rows = []
t = data("cross").pivot(index="asset", columns="case", values="held_db")
for n, r in t.iterrows():
    for s in (17, 43):
        d = "D" + str(s)
        row = dict(
            asset=n,
            seed=s,
            D=r[d],
            T=r["Tx5x4"],
            D_geo_T_mat=r[d + "_Tx5x4"],
            T_geo_D_mat=r["Tx5x4_" + d],
            swap_mat_db=r[d + "_Tx5x4"] - r[d],
            swap_geo_db=r["Tx5x4_" + d] - r[d],
        )
        for key in ["colorAO", "normalXY", "roughMetal", "detail"]:
            row["swap_" + key + "_db"] = r[d + "_swap_" + key] - r[d]
        rows.append(row)
pd.DataFrame(rows).to_csv(folder / "substitutions.csv", index=False)
print(
    len(data("rebuilt")),
    data("rebuilt").sha_match.sum(),
    len(data("rewrapped")),
    len(data("hybrid_views")),
    len(data("weld_views")),
)
