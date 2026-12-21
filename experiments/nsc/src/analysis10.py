from summary import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

read = lambda name: pd.read_csv("raw/" + name + ".csv")


def run():
    x = read("all")
    p = read("paired")
    assert len(x) == len(list(Path("streams").glob("*.s10"))) == 703
    assert len(x[x.method == "D"]) == 48 and len(x[x.method == "F"]) == 48
    assert len(read("truncations")) == 156
    assert np.isfinite(x.p99).all()
    stats = [
        "raw",
        "gzip",
        "db",
        "unseen_db",
        "p99",
        "surface99",
        "passed",
        "held_ok",
        "flips",
        "new_pairs",
    ]
    z = x[x.method.isin(["FZ", "FSZ", "UZ"])]
    assert len(z) == 120 and z.groupby(["asset", "rate"]).raw.nunique().eq(1).all()
    save(z, "equal")
    pieces = []
    for n, df in z.groupby("asset"):
        for r, j in df.groupby("rate"):
            for s in [17, 43]:
                u = j[(j.method == "FZ") & (j.seed == s)].iloc[0]
                for partner in ["FSZ", "UZ"]:
                    b = j[
                        (j.method == partner)
                        & (j.seed == (17 if partner == "UZ" else s))
                    ].iloc[0]
                    pieces.append(
                        dict(
                            asset=n,
                            rate=r,
                            seed=s,
                            candidate=u.file,
                            ref=b.file,
                            ref_tag=partner,
                            same_B=u.raw,
                            both_ok=u.passed and u.held_ok and b.passed and b.held_ok,
                            **{k: float(u[k]) - float(b[k]) for k in stats},
                        )
                    )
    save(pieces, "equal_deltas")
    q = x[x.method.isin(["D", "DS", "F", "FS", "FW", "L", "I", "FZ", "FSZ", "UZ"])]
    g = q.groupby(["asset", "method", "rate"])
    a = (
        g[stats[:6]]
        .mean()
        .join(g[["passed", "held_ok"]].all())
        .join(g.size().rename("seeds"))
        .reset_index()
    )
    save(a, "rates")
    rows = []
    for n in x.asset.unique():
        for mode in ["T", "I", "D", "DS", "F", "FS", "L", "U"]:
            j = x[
                (x.asset == n)
                & (x.method.str.startswith("T") if mode == "T" else x.method.eq(mode))
            ]
            ok = j[j.passed & j.held_ok]
            if mode in ["D", "DS", "F", "FS"]:
                ok = ok[ok.groupby("rate").seed.transform("size") == 2]
            for key in ["raw", "gzip"]:
                if ok.empty:
                    rows.append(dict(asset=n, method=mode, measure=key))
                    continue
                if mode in ["D", "DS", "F", "FS"]:
                    k = ok.groupby("rate")[key].mean().idxmin()
                    w = ok[ok.rate == k]
                else:
                    w = ok.nsmallest(1, key)
                rows.append(
                    dict(
                        asset=n,
                        method=mode,
                        measure=key,
                        files=" ".join(w.file),
                        cost=w[key].mean(),
                        db=w.db.mean(),
                        held=w.unseen_db.mean(),
                        p99=w.p99.max(),
                    )
                )
    save(rows, "gate_cost")
    for key in ["cpu21", "software"]:
        src = read(key)
        if key == "software":
            save(
                src.groupby(["asset", "method", "stage", "level"])
                .sync_ms.quantile([0.5, 0.95])
                .unstack()
                .reset_index(),
                "software_by_level",
            )
    pc = read("compute")
    assert pc.u8_delta.max() <= 1 and len(pc) == 72
    for tag in ["D", "F"]:
        print(tag, pc.loc[pc["mode"] == tag, ["vertices", "n_diff"]].sum().to_dict())
    for n in ["rock", "plate"]:
        for tag in "ABCDEF":
            r = x[x.file == n + "-" + tag + "-1-17"].iloc[0]
            assert r.changed > 0
    print(
        "N",
        len(x),
        "views",
        len(read("views")),
        "gate",
        x.passed.sum(),
        "hold+gate",
        (x.passed & x.held_ok).sum(),
    )
    print("equal", z.groupby("method")[["passed", "held_ok"]].sum())
    print(
        "sphere",
        a[(a["method"].isin(["FZ", "FSZ", "UZ"])) & a.passed & a.held_ok]
        .groupby("method")
        .size(),
    )
    for k in ["D-DS", "D-L", "F-FS", "FW-F"]:
        j = p[p.pair == k]
        print(
            k,
            len(j),
            int((j.gzip < 0).sum()),
            j.gzip.mean(),
            j.unseen_db.mean(),
            j.unseen_db.median(),
            j.both.sum(),
        )


def charts():
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#d3dede",
            "axes.labelcolor": "#47585c",
            "xtick.color": "#485e62",
            "ytick.color": "#485e62",
            "axes.titleweight": "bold",
            "axes.unicode_minus": False,
        }
    )
    x = read("pilot")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, n in enumerate(["plate", "rock"]):
        q = x[x.asset == n].set_index("method").loc[list("ABCDEF") + ["L", "T"]]
        a = ax[i]
        colors = np.where(q.passed, "#138272", "#bc552e")
        a.barh(q.index, q.p99, color=colors, height=0.57)
        a.set_xscale("log")
        a.set_xlim(1, 3300)
        a.axvline(100, c="#47585c", ls="--", lw=1)
        for j, k in enumerate(q.p99):
            a.text(k * 1.08, j, f"{k:.1f}", va="center", fontsize=10)
        a.set_xlabel("位置误差 P99（ppm，对数轴）")
        a.set_title(["金属板　·　4,096 点", "岩石　·　7,914 点"][i], loc="left")
        a.invert_yaxis()
    fig.tight_layout(w_pad=2)
    fig.savefig("plots/geometry.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    x = read("rates")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6))
    for ax, n, title in zip(
        axes.ravel(),
        ["rock", "plate", "wave", "wall"],
        ["原生岩石", "金属板", "函数曲面", "砖墙"],
    ):
        for mode, color in zip(
            ["D", "DS", "L", "F", "FS", "I"],
            ["#0c9188", "#135980", "#8a9771", "#eb7132", "#8948a5", "#363a42"],
        ):
            q = x[x.asset.eq(n) & x.method.eq(mode)].sort_values("rate")
            good = q.passed & q.held_ok
            ax.plot(
                q.gzip / 1024,
                q.unseen_db,
                "-o",
                c=color,
                label=mode,
                lw=1.35,
                mfc="white",
            )
            ax.scatter(q[good].gzip / 1024, q[good].unseen_db, s=46, c=color, zorder=3)
        ref = read("all")
        ref = ref[ref.asset.eq(n) & ref.method.str.startswith("T")]
        k = ref.passed & ref.held_ok
        ax.scatter(
            ref.gzip / 1024,
            ref.unseen_db,
            marker="x",
            s=22,
            color="#aaa",
            lw=1,
            label="传统",
        )
        ax.scatter(
            ref[k].gzip / 1024, ref[k].unseen_db, marker="s", s=20, color="#494949"
        )
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.16)
        ax.set_ylabel("保留视角 PSNR（dB）")
        ax.set_xlabel("整件 Gzip（KiB）")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=7,
        loc="upper center",
        frameon=False,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935], w_pad=2, h_pad=1.5)
    fig.savefig("plots/curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
    charts()
