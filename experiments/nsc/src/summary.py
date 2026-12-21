import pandas as pd, numpy as np, json, hashlib, csv, sys
from pathlib import Path


def save(x, n):
    df = x if isinstance(x, pd.DataFrame) else pd.DataFrame(x)
    df.to_csv("raw/" + n + ".csv", index=False, float_format="%.9g")
    return df


def logs():
    stat = []
    views = []
    ledger = []
    cpu = []
    prefix = []
    for path in sorted(Path("streams").glob("*.s10")):
        name = path.stem
        j = json.load(open("raw/eval/" + name + ".json"))
        l = json.load(open("raw/logs/" + name + ".json"))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == l["sha"]
        d = j["stats"]
        assert d["raw"] == sum(x["B"] for x in j["bytes"]) == path.stat().st_size
        stat.append(d)
        for i, q in enumerate(j["views"]):
            views.append(dict(file=name, view=i, held=i >= 6, **q))
        for q in j["bytes"]:
            ledger.append(dict(file=name, **q))
        for i, q in enumerate(l["warm"]):
            cpu.append(
                dict(file=name, repeat=i, first=l["first"], read=l["read_ms"], ms=q)
            )
        if l["ends"]:
            for level, k in enumerate(l["ends"][:2]):
                part = path.with_suffix(".p" + str(level))
                assert part.read_bytes() == path.read_bytes()[:k]
                prefix.append(
                    dict(
                        file=name,
                        level=level,
                        bytes=k,
                        sha256=hashlib.sha256(part.read_bytes()).hexdigest(),
                    )
                )
    x = save(stat, "all")
    save(views, "views")
    save(ledger, "bytes")
    save(cpu, "cpu")
    save(prefix, "truncations")
    train = []
    for file in ["fit", "Efit", "expand", "fair", "repair"]:
        for row in Path("raw/" + file + ".log").read_text().splitlines():
            if " [[" not in row:
                continue
            name, sz, z, ms, vals = row.split(" ", 4)
            n, tag, r, seed = name.split("-")
            if (
                file == "expand"
                and tag == "DS"
                and n in ["plate", "wave", "wall", "leather"]
            ):
                continue
            for j, (step, loss) in enumerate(json.loads(vals)):
                train.append(
                    dict(file=name, fit_s=ms, head=j // 3, step=step, loss=loss)
                )
    save(train, "training")
    return x


def table(x):
    measures = [
        "raw",
        "gzip",
        "p99",
        "surface99",
        "rms",
        "n_p95",
        "db",
        "unseen_db",
        "worst",
        "iou",
        "cpu50",
        "passed",
        "held_ok",
    ]
    comp = []
    mats = []
    eligible = []
    near = []
    for n, sub in x.groupby("asset"):
        for a, b in [
            ("A", "AS"),
            ("AF", "AS"),
            ("A", "AF"),
            ("D", "DS"),
            ("D", "L"),
            ("F", "FS"),
            ("F", "U"),
            ("FW", "F"),
            ("C", "T"),
            ("E", "EQ"),
        ]:
            for r in range(3):
                for seed in [17, 43]:
                    u = sub[(sub.method == a) & (sub.rate == r) & (sub.seed == seed)]
                    v = sub[
                        (sub.method == b)
                        & (sub.rate == r)
                        & (sub.seed == (17 if b in ["L", "U"] else seed))
                    ]
                    if len(u) * len(v) == 0:
                        continue
                    u, v = u.iloc[0], v.iloc[0]
                    if a in ["A", "AF"] or b == "DS":
                        assert u.raw == v.raw
                    comp.append(
                        dict(
                            asset=n,
                            pair=a + "-" + b,
                            rate=r,
                            seed=seed,
                            v1=u.file,
                            v2=v.file,
                            raw_rel=u.raw / v.raw - 1,
                            gzip_rel=u.gzip / v.gzip - 1,
                            both=u.passed and v.passed and u.held_ok and v.held_ok,
                            **{k: float(u[k]) - float(v[k]) for k in measures},
                        )
                    )
        x1 = sub[sub.passed & sub.held_ok]
        for kind, grp in [
            ("meshopt_ASTC", sub.method.str.startswith("T")),
            ("I", sub.method == "I"),
            ("D", sub.method == "D"),
            ("DS", sub.method == "DS"),
            ("F", sub.method == "F"),
            ("FS", sub.method == "FS"),
            ("L", sub.method == "L"),
        ]:
            y = x1.loc[grp.loc[x1.index]].copy()
            if kind in ["D", "DS", "F", "FS"]:
                y = y[y.groupby("rate").seed.transform("size") == 2]
            if y.empty:
                eligible.append(dict(asset=n, group=kind))
                continue
            rr = y.groupby("rate").gzip.mean().idxmin()
            if kind in ["D", "DS", "F", "FS"]:
                y = y[y.rate == rr]
            else:
                y = y.nsmallest(1, "gzip")
            eligible.append(
                dict(
                    asset=n,
                    group=kind,
                    point="+".join(y.file),
                    **{k: y[k].mean() for k in measures},
                )
            )
        for refname, mask in [
            ("T", sub.method.str.startswith("T")),
            ("I", sub.method == "I"),
            ("L", sub.method == "L"),
            ("DS", sub.method == "DS"),
            ("FS", sub.method == "FS"),
        ]:
            ref = sub[mask]
            for row in sub[
                sub.method.isin(
                    [
                        "A",
                        "AF",
                        "B",
                        "C",
                        "D",
                        "E",
                        "F",
                        "FS",
                        "DS",
                        "FX",
                        "BX",
                        "CX",
                        "DPX",
                        "U",
                    ]
                )
            ].itertuples():
                z = ref
                if refname in ["DS", "FS"]:
                    z = z[z.seed == row.seed]
                for key in ["raw", "gzip"]:
                    val = getattr(row, key)
                    c = z[(z[key] / val - 1).abs() <= 0.03]
                    if len(c):
                        a = c.sort_values(
                            ["held_ok", "passed", "unseen_db"], ascending=False
                        ).iloc[0]
                        near.append(
                            dict(
                                asset=n,
                                candidate=row.file,
                                ref=a.file,
                                baseline=refname,
                                budget=key,
                                cand_B=val,
                                ref_B=a[key],
                                same=val == a[key],
                                both_ok=row.passed
                                and row.held_ok
                                and a.passed
                                and a.held_ok,
                                delta_db=row.db - a.db,
                                delta_hold=row.unseen_db - a.unseen_db,
                                delta_p99=row.p99 - a.p99,
                            )
                        )
                if not row.passed or not row.held_ok:
                    continue
                z = z[z.passed & z.held_ok]

                # Matched comparison against minimum baseline meeting the candidate's quality.
                def edges(a, b):
                    return (
                        a.db >= b.db - 0.2
                        and a.unseen_db >= b.unseen_db - 0.2
                        and a.worst >= b.worst - 0.5
                        and a.unseen_worst >= b.unseen_worst - 0.5
                        and a.p99 <= max(10, b.p99 * 1.1)
                    )

                for direction in ["symmetric", "at_least"]:
                    options = [
                        a
                        for a in z.itertuples()
                        if edges(a, row) and (direction == "at_least" or edges(row, a))
                    ]
                    if options:
                        best = min(options, key=lambda a: a.gzip)
                        mats.append(
                            dict(
                                asset=n,
                                candidate=row.file,
                                ref=best.file,
                                baseline=refname,
                                rule=direction,
                                cand_raw=row.raw,
                                ref_raw=best.raw,
                                cand_B=row.gzip,
                                ref_B=best.gzip,
                                save_pct=100 * (1 - row.gzip / best.gzip),
                                delta_db=row.db - best.db,
                                delta_hold=row.unseen_db - best.unseen_db,
                                delta_p99=row.p99 - best.p99,
                            )
                        )
    comp = save(comp, "paired")
    save(eligible, "minimum")
    save(mats, "matched")
    save(near, "budget")
    save(
        comp.groupby(["pair", "rate"])[
            ["raw", "gzip", "db", "unseen_db", "p99", "both"]
        ]
        .agg(
            {
                "raw": "mean",
                "gzip": "mean",
                "db": "mean",
                "unseen_db": "mean",
                "p99": "mean",
                "both": "sum",
            }
        )
        .reset_index(),
        "paired_means",
    )
    pre = x[
        (
            x.method.isin(
                [
                    "A",
                    "B",
                    "C",
                    "D",
                    "E",
                    "F",
                    "T",
                    "I",
                    "AS",
                    "AF",
                    "DS",
                    "FS",
                    "L",
                    "U",
                    "EQ",
                ]
            )
        )
        & x.asset.isin(["plate", "rock"])
        & (x.seed == 17)
        & (x.rate == 1)
    ]
    save(pre, "pilot")


def other():
    for k, g, cols in [
        ("software", ["asset", "method", "stage"], ["sync_ms", "query_ms"]),
        ("cpu21", ["asset", "method"], ["gunzip_ms", "cpu_ms"]),
        ("page_time", ["asset", "mode", "state"], ["B", "cpu_ms"]),
    ]:
        df = pd.read_csv("raw/" + k + ".csv")
        j = df.groupby(g)
        z = (
            j[cols]
            .median()
            .add_suffix("_p50")
            .join(j[cols].quantile(0.95).add_suffix("_p95"))
            .join(j.size().rename("N"))
        )
        save(z.reset_index(), k + "_summary")
    x = pd.read_csv("raw/motion.csv")
    save(
        x.groupby(["asset", "method"])
        .agg(
            db=("db", "mean"),
            worst=("db", "min"),
            iou=("iou", "min"),
            delta95=("delta95", "mean"),
            jump=("jump_db", "mean"),
            max_switch=("jump_db", "min"),
        )
        .reset_index(),
        "temporal",
    )
    ledger = pd.read_csv("raw/bytes.csv")
    fixed = ledger[ledger.key.str.match(r"^(book|h[0-3])")].groupby("file").B.sum()
    base = pd.read_csv("raw/all.csv")
    rows = []
    for k in range(3):
        for seed in [17, 43]:
            names = [f"plate-F-{k}-{seed}"] + [
                f"{n}-FW-{k}-{seed}" for n in ["wall", "leather", "wave"]
            ]
            j = base[base.file.isin(names)]
            cost = fixed[names[0]]
            rows.append(
                dict(
                    rate=k,
                    seed=seed,
                    payload_shared_B=cost,
                    one_B=j[j.asset == "plate"].raw.iloc[0],
                    four_separate_B=j.raw.sum(),
                    four_reuse_est=j.raw.sum() - 3 * cost,
                    passes=j.passed.sum(),
                )
            )
    save(rows, "amortize")


if __name__ == "__main__":
    x = logs()
    table(x)
    other()
    print(len(x), x.passed.sum())
