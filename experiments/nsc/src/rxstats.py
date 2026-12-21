import pandas as pd

q = pd.read_csv("raw/rewrap.csv")
a = pd.read_csv("raw/all.csv")
a = a[a.method.eq("L")].set_index(["asset", "rate"])
t = []
for (n, k), g in q.groupby(["asset", "rate"]):
    r = a.loc[n, k]
    for s in [17, 43]:
        d = dict(asset=n, rate=k, seed=s, ok=r.passed and r.held_ok, L0=r.gzip)
        for m in ["D", "DS", "L"]:
            y = g[g["mode"].eq(m) & (g.seed.eq(s) | g["mode"].eq("L"))]
            assert len(y) == 2
            for row in y.itertuples():
                d[m + "z" + str(row.zig)] = row.weighted_gzip
            d[m] = y.weighted_gzip.min()
        d["L"] = min(d["L0"], d["L"])
        d.update(
            D_minus_DS=d["D"] - d["DS"],
            D_minus_L=d["D"] - d["L"],
            DS_minus_L=d["DS"] - d["L"],
        )
        t.append(d)
x = pd.DataFrame(t)
x.to_csv("raw/rewrap_pairs.csv", index=False)
for g in [x, x[x.ok]]:
    print(
        len(g),
        g[["D_minus_DS", "D_minus_L", "DS_minus_L"]]
        .agg(["mean", "median", "min", "max", "sum"])
        .round(2),
    )
    print("wins", (g.D < g.DS).sum(), (g.D < g.L).sum(), (g.DS < g.L).sum())
print(x[(x.asset == "rock") & (x.seed == 17)].to_string(index=False))
