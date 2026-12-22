"""Post-run NSC 15 analysis, gate verification, publication figures & master HTML gallery builder."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ext_common import AUX_WHIRLWIND_BC47_B, DEFAULT_NIGHT, ROOT, eval_gates, write_csv

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _f(val: Any, default: float = float("nan")) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def build_master_tables(night: Path, out: Path) -> dict[str, list[dict[str, Any]]]:
    summary = _read_csv(night / "summary.csv")
    pairs = _read_csv(night / "pairs.csv")
    views = _read_csv(night / "views.csv")

    # Group views by (case, variant) to isolate geo_only / material_pbr / off / color / clay
    view_lookup: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for v in views:
        view_lookup.setdefault((v["case"], v["variant"]), []).append(v)

    master_rows = []
    for r in summary:
        c = r["case"]
        pbr_v = view_lookup.get((c, "pbr"), [])
        geo_v = view_lookup.get((c, "geo_only"), [])
        mat_v = view_lookup.get((c, "material_pbr"), [])
        off_v = view_lookup.get((c, "off"), [])

        min_frame = min((_f(x["psnr_db"], 0.0) for x in pbr_v), default=0.0)
        sh_vals = [_f(x["roi_sharp_ratio"], 0.0) for x in pbr_v]
        enriched = {
            **r,
            "min_frame_db": min_frame,
            "min_sharp_ratio": min(sh_vals, default=0.0),
            "max_sharp_ratio": max(sh_vals, default=0.0),
            "geo_only_worst_roi_db": min((_f(x["roi_psnr_db"]) for x in geo_v), default=float("nan")),
            "mat_pbr_worst_roi_db": min((_f(x["roi_psnr_db"]) for x in mat_v), default=float("nan")),
            "mat_pbr_mean_db": float(np.mean([_f(x["psnr_db"]) for x in mat_v])) if mat_v else float("nan"),
            "off_worst_roi_db": min((_f(x["roi_psnr_db"]) for x in off_v), default=float("nan")),
        }
        gates = eval_gates(enriched)
        enriched.update(gates)
        master_rows.append(enriched)

    write_csv(out / "master_cases.csv", master_rows)

    # Audit summary table across all NSC14 / NSC13 audited archives
    audit_dirs = sorted((night / "audit").glob("*/screen/views.csv"))
    audit_rows = []
    for vp in audit_dirs:
        vlist = _read_csv(vp)
        pbr = [x for x in vlist if x["variant"] == "pbr"]
        if not pbr:
            continue
        cname = vp.parent.parent.name
        wcsv = vp.parent / "warm_draw.csv"
        wrows = _read_csv(wcsv)
        pbr_draw = [x for x in wrows if x["variant"] == "pbr"]
        audit_rows.append({
            "audit_case": cname,
            "views": len(pbr),
            "mean_db": float(np.mean([_f(x["psnr_db"]) for x in pbr])),
            "worst_roi_db": min(_f(x["roi_psnr_db"]) for x in pbr),
            "min_edge": min(_f(x["roi_edge_corr"]) for x in pbr),
            "min_iou": min(_f(x["iou"]) for x in pbr),
            "mat_pbr_worst_roi_db": min((_f(x["roi_psnr_db"]) for x in vlist if x["variant"] == "material_pbr"), default=float("nan")),
            "geo_only_worst_roi_db": min((_f(x["roi_psnr_db"]) for x in vlist if x["variant"] == "geo_only"), default=float("nan")),
            "draw4k_p50_ms": float(np.median([_f(x["p50_ms"]) for x in pbr_draw if _f(x.get("p50_ms")) == _f(x.get("p50_ms"))])) if pbr_draw else float("nan"),
        })
    write_csv(out / "master_audit.csv", audit_rows)
    return {"cases": master_rows, "pairs": pairs, "audit": audit_rows}


def plot_p0_diagnostics(night: Path, fig_dir: Path) -> None:
    aux = _read_csv(night / "audit" / "aux" / "aux.csv")
    if not aux:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=160)

    # Panel A: Aux byte & error correction
    png_mb = sum(_f(r["png_B"], 0) for r in aux) / 1e6
    old_mb = sum(_f(r["original_script_B"], 0) for r in aux) / 1e6
    new_mb = sum(_f(r["corrected_B"], 0) for r in aux) / 1e6
    old_mae = np.mean([_f(r["old_MAE_u8"], 0) for r in aux if r["mode"] == "L"])
    new_mae = np.mean([_f(r["new_MAE_u8"], 0) for r in aux if r["mode"] == "L"])

    ax = axes[0]
    bars = ax.bar(["原始 PNG\n(误标为 AO)", "NSC14 误用\nRGBA→BC4", "修正 Tight R8\nBC4+Alpha BC7"], [png_mb, old_mb, new_mb], color=["#5c6b73", "#c94c4c", "#2d7d9a"])
    ax.set_ylabel("辅助纹理真实压缩体积 (MB)")
    ax.set_title("Whirlwind-4K 辅助贴图 (Clearcoat + Emissive + Hologram)")
    for b, lbl in zip(bars, [f"{png_mb:.2f} MB", f"{old_mb:.2f} MB\n(MAE {old_mae:.1f}/255 崩坏)", f"{new_mb:.2f} MB\n(MAE {new_mae:.2f}/255)"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, lbl, ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, png_mb * 1.25)

    # Panel B: Frame & Normal restoration on Whirlwind-4K (P0 normal/frame probe)
    cats = ["重算帧\nrecalc", "八面体 N\noct8_N", "八面体 TBN\noct8_TBN", "原顶点帧\norig_TBN"]
    full_plate = [29.00, 49.35, 49.29, 49.97]
    disp8_plate = [21.13, 18.89, np.nan, np.nan]
    x = np.arange(len(cats))
    w = 0.36
    ax2 = axes[1]
    b1 = ax2.bar(x - w / 2, full_plate, width=w, label="Full 拓扑 (173k 面)", color="#2d7d9a")
    b2 = ax2.bar(x[:2] + w / 2, disp8_plate[:2], width=w, label="Disp8 低模 (10.8k→173k)", color="#d9822b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Plate 局部视角 PBR PSNR (dB)")
    ax2.set_title("P0 切线帧恢复对照（Whirlwind-4K 3840×2160）")
    ax2.axhline(32.0, color="#2e8b57", ls="--", lw=1.2, label="严格 ROI 门槛 (32 dB)")
    ax2.legend(fontsize=8)
    ax2.set_ylim(10, 56)
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", fontsize=8)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "nsc15_p0_diagnostics.png")
    plt.close(fig)


def plot_p2_pairs(night: Path, rows: list[dict[str, Any]], fig_dir: Path) -> None:
    targets = ["flat", "disp8", "dn", "rebake", "S", "J", "A", "B", "C", "Cw"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    for col, asset in enumerate(["Whirlwind-4K", "Beast"]):
        sub = [r for r in rows if r["asset"] == asset and "primary-" in r["case"]]
        if not sub:
            continue
        p99s, degs, rois, labels = [], [], [], []
        for v in targets:
            matches = [r for r in sub if r["variant"] == v]
            if not matches:
                continue
            labels.append(v)
            p99s.append(np.mean([_f(m["p99"]) for m in matches]))
            rois.append(np.mean([_f(m["worst_roi_db"]) for m in matches]))
            degs.append(np.mean([_f(m.get("valid_deg")) for m in matches]))
        x = np.arange(len(labels))
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        colors = ["#6c757d" if v in ("flat", "dn", "disp8") else ("#e09f3e" if v == "rebake" else "#2a6f97") for v in labels]
        bars = ax_top.bar(x, rois, color=colors)
        ax_top.axhline(28.0, color="#c94c4c", ls="--", lw=1, label="初筛 ROI 门槛 28 dB")
        ax_top.axhline(32.0, color="#2e8b57", ls=":", lw=1.2, label="严格 ROI 门槛 32 dB")
        ax_top.set_xticks(x)
        ax_top.set_xticklabels(labels)
        ax_top.set_ylabel("最差 ROI PBR PSNR (dB)")
        ax_top.set_title(f"{asset} · 主配对阶梯画质 (S17/S43 均值)")
        ax_top.legend(fontsize=8)
        for b in bars:
            ax_top.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.2f}", ha="center", fontsize=8)

        bars2 = ax_bot.bar(x, p99s, color=colors)
        ax_bot.axhline(1000.0, color="#c94c4c", ls="--", lw=1, label="初筛 P99 ≤ 1000 ppm")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(labels)
        ax_bot.set_ylabel("双向最坏几何 P99 (ppm)")
        ax_bot.set_title(f"{asset} · 双向 P99 几何误差与着色法线误差")
        ax_bot.legend(loc="upper right", fontsize=8)
        # Overlay valid_deg where available
        ax2 = ax_bot.twinx()
        valid_pts = [(xi, d) for xi, d in zip(x, degs) if d == d]
        if valid_pts:
            vx, vd = zip(*valid_pts)
            ax2.plot(vx, vd, "o-", color="#9b2226", lw=2, label="着色法线均角 (°)")
            ax2.set_ylabel("着色法线均角误差 (°)", color="#9b2226")
            ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "nsc15_p2_pairs_tradeoff.png")
    plt.close(fig)


def plot_p3_alloc_heatmap(ext_dir: Path, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160, subplot_kw={"projection": "3d"})
    plotted = False
    for idx, asset in enumerate(["Beast", "Whirlwind-4K"]):
        hm = _read_csv(ext_dir / "allocate" / f"allocation_heatmap_{asset}_25.csv")
        if not hm:
            axes[idx].set_title(f"{asset} (未运行)")
            continue
        plotted = True
        xs = np.array([_f(r["cx"]) for r in hm])
        ys = np.array([_f(r["cy"]) for r in hm])
        zs = np.array([_f(r["cz"]) for r in hm])
        lvls = np.array([_f(r["level"]) for r in hm])
        sz = np.clip(np.sqrt([_f(r["draw_F"], 100) for r in hm]) * 1.6, 12, 180)
        sc = axes[idx].scatter(xs, zs, ys, c=lvls, s=sz, cmap="viridis", vmin=0, vmax=2, alpha=0.88, edgecolors="k", linewidths=0.4)
        axes[idx].set_title(f"{asset} 局部自适配 3D 级别热图 (25% 预算)")
        axes[idx].set_xlabel("X")
        axes[idx].set_ylabel("Z")
        axes[idx].set_zlabel("Y")
    if plotted:
        fig.subplots_adjust(left=0.03, right=0.87, wspace=0.14)
        cax = fig.add_axes([0.90, 0.18, 0.018, 0.64])
        fig.colorbar(sc, cax=cax, label="所选细分等级 (0=平面基座, 1=4x, 2=16x)")
        fig.savefig(fig_dir / "nsc15_p3_alloc_heatmap.png")
    plt.close(fig)


def plot_p3_pareto(
    cases: list[dict[str, Any]],
    ns13_fixed: list[dict[str, Any]],
    packs: list[dict[str, Any]],
    high_rebake: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    # Row 0: Storage Pareto (Whirlwind-4K & Beast)
    # Row 1: Rendering Pareto (draw_F vs worst_roi_db & p99)
    for col, asset in enumerate(["Whirlwind-4K", "Beast"]):
        ax_s = axes[0, col]
        ax_r = axes[1, col]
        sub = [r for r in cases if r["asset"] == asset]
        hr = [r for r in high_rebake if r["asset"] == asset]
        n13 = [r for r in ns13_fixed if r["asset"] == asset]
        pk = [r for r in packs if r["asset"] == asset]

        def scatter_grp(pts, xk, yk, scale_x, lbl, clr, mk, sz=52):
            if not pts:
                return
            xs = [_f(r[xk]) * scale_x for r in pts]
            ys = [_f(r[yk]) for r in pts]
            ax_s.scatter(xs, ys, label=lbl, color=clr, marker=mk, s=sz, alpha=0.88)

        scatter_grp([r for r in sub if r["variant"] in ("S", "J", "A", "B", "C") and "primary-" in r["case"]],
                    "total_B", "worst_roi_db", 1e-6, "NSC15 主配对 (原始未压 bank)", "#2a6f97", "o")
        scatter_grp([r for r in sub if r["variant"] in ("disp8", "dn", "rebake") and "primary-" in r["case"]],
                    "total_B", "worst_roi_db", 1e-6, "NSC15 6.25% 几何/重烘焙", "#e09f3e", "s")
        scatter_grp(hr, "total_B", "worst_roi_db", 1e-6, "25%/50% 高基模+物理重烘焙", "#9b2226", "^", 68)
        scatter_grp(pk, "actual_MB", "worst_roi_db", 1.0, "NSC15+FNTC/BC7 真包配比", "#6a4c93", "P", 70)
        scatter_grp(n13, "ns13_B", "worst_roi_db", 1e-6, "T0/NSC13 实测 (.ns13 实重)", "#2e8b57", "D", 65)

        ax_s.axhline(28.0, color="#c94c4c", ls="--", lw=1)
        ax_s.axhline(32.0, color="#2e8b57", ls=":", lw=1.2)
        ax_s.set_xlabel("完整归档体积 (MB)")
        ax_s.set_ylabel("最差 1024² ROI PBR PSNR (dB)")
        ax_s.set_title(f"{asset} · Storage Pareto (实测磁盘体积 vs 最差 ROI)")
        ax_s.legend(fontsize=7.5)
        ax_s.grid(alpha=0.25)

        # Rendering Pareto: draw_F (k tris) vs P99 ppm (log scale)
        all_pts = sub + hr + pk
        if all_pts:
            x_tri = [_f(r["draw_F"]) / 1e3 for r in all_pts if _f(r["draw_F"]) == _f(r["draw_F"])]
            y_p99 = [_f(r["p99"]) for r in all_pts if _f(r["draw_F"]) == _f(r["draw_F"])]
            c_roi = [_f(r["worst_roi_db"]) for r in all_pts if _f(r["draw_F"]) == _f(r["draw_F"])]
            sc = ax_r.scatter(x_tri, y_p99, c=c_roi, cmap="viridis", vmin=18, vmax=40, s=52, alpha=0.9, edgecolors="k", linewidths=0.3)
            fig.colorbar(sc, ax=ax_r, label="最差 ROI dB")
        ax_r.axhline(1000.0, color="#c94c4c", ls="--", lw=1, label="P99 ≤ 1000 ppm")
        ax_r.axhline(500.0, color="#2e8b57", ls=":", lw=1.2, label="严格 P99 ≤ 500 ppm")
        ax_r.set_yscale("log")
        ax_r.set_xlabel("最终渲染三角形数 (K Triangles)")
        ax_r.set_ylabel("双向最坏 P99 误差 (ppm, log)")
        ax_r.set_title(f"{asset} · Rendering Pareto (渲染面数 vs 几何 P99 & 画质)")
        ax_r.legend(fontsize=8)
        ax_r.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "nsc15_p3_storage_pareto.png")
    plt.close(fig)


def plot_p4_runtime_anim(ext_dir: Path, fig_dir: Path) -> None:
    rt_files = sorted((ext_dir / "runtime").glob("nsc15_runtime_*.csv"))
    geo_files = sorted((ext_dir / "runtime").glob("geomorph_*.csv"))
    if not rt_files and not geo_files:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    if rt_files:
        rrows = [row for fp in rt_files for row in _read_csv(fp)]
        labels = [r["case"].replace("Whirlwind-4K-", "WW-").replace("Beast-", "B-") for r in rrows]
        x = np.arange(len(labels))
        d0 = np.array([_f(r["disk_read_ms"], 0) + _f(r["bank_zstd_bc5_ms"], 0) for r in rrows])
        d1 = np.array([_f(r["decode_subdiv_disp_guard_ms"], 0) for r in rrows])
        d2 = np.array([_f(r["gl_upload_mip_ms"], 0) for r in rrows])
        ax = axes[0]
        ax.bar(x, d0, label="磁盘 + BC5 Zstd 解码", color="#5c6b73")
        ax.bar(x, d1, bottom=d0, label="基模 + 细分 + 神经位移 + 防护", color="#2a6f97")
        ax.bar(x, d2, bottom=d0 + d1, label="GL 上传 + Mip 生成", color="#e09f3e")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("冷加载阶段耗时 (ms)")
        ax.set_title("RTX 5060 Ti 真实冷加载阶段拆解")
        ax.legend(fontsize=8)
    if geo_files:
        ax2 = axes[1]
        for fp in geo_files:
            grows = _read_csv(fp)
            if not grows:
                continue
            xs = [_f(r["geomorph_alpha"]) for r in grows]
            ys = [_f(r["p99_ppm"]) for r in grows]
            ax2.plot(xs, ys, "o-", label=grows[0]["case"].replace("Whirlwind-4K-", "WW-").replace("Beast-", "B-"))
        ax2.set_xlabel("Geomorphing 混合因子 α (0=Flat 平面基座 -> 1=完整神经位移)")
        ax2.set_ylabel("双向 P99 几何误差 (ppm)")
        ax2.set_title("跨 LOD0<->LOD2 连续 Geomorphing 过渡曲线")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "nsc15_p4_runtime_anim.png")
    plt.close(fig)


def build_master_gallery(night: Path) -> None:
    """Extend report15 gallery cleanly to include BOTH cases/, audit/, and cross/ns13_* views."""
    import sys
    sys.path.insert(0, str(ROOT / "experiments" / "nsc15"))
    import report15

    all_views = []
    for root_dir, tag in [
        (night / "cases", ""),
        (night / "audit", "[Audit] "),
        (night / "extensions" / "cross", "[NSC13-RootFix] "),
        (night / "extensions" / "high_rebake", "[HighRebake] "),
    ]:
        if not root_dir.exists():
            continue
        for vpath in sorted(root_dir.rglob("views*.csv")):
            with vpath.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    pdir = vpath.parent
                    case_label = tag + (pdir.parent.name if pdir.name == "screen" else pdir.name)
                    row = dict(case=case_label, root=pdir.relative_to(night).as_posix(), **r)
                    # Normalize variant column name if absent
                    row.setdefault("variant", "pbr")
                    row.setdefault("x", 0)
                    row.setdefault("y", 0)
                    row.setdefault("width", 3840)
                    row.setdefault("height", 2160)
                    all_views.append(row)
    html = report15.PAGE.replace("DATA", json.dumps(all_views).replace("<", "\\u003c"))
    html = html.replace("NSC 15 · 局部检查", "NSC 15 · 全资产 4K 交互式总览画廊")
    (night / "master-gallery.html").write_text(html, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--night", type=Path, default=DEFAULT_NIGHT)
    p.add_argument("--fig-dir", type=Path, default=ROOT / "docs" / "figures")
    a = p.parse_args()
    a.fig_dir.mkdir(parents=True, exist_ok=True)
    out = a.night / "extensions" / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    ext_dir = a.night / "extensions"
    tables = build_master_tables(a.night, out)
    ns13_fixed = _read_csv(ext_dir / "cross" / "ns13_fixed_root_summary.csv")
    packs = _read_csv(ext_dir / "packs" / "whirlwind_matched_brackets.csv") + _read_csv(ext_dir / "packs" / "extra_packs_summary.csv")
    high_rebake = _read_csv(ext_dir / "high_rebake" / "high_rebake_summary.csv")
    plot_p0_diagnostics(a.night, a.fig_dir)
    plot_p2_pairs(a.night, tables["cases"], a.fig_dir)
    plot_p3_alloc_heatmap(ext_dir, a.fig_dir)
    plot_p3_pareto(tables["cases"], ns13_fixed, packs, high_rebake, a.fig_dir)
    plot_p4_runtime_anim(ext_dir, a.fig_dir)
    build_master_gallery(a.night)
    print(f"Analyzed {len(tables['cases'])} cases, {len(tables['audit'])} audit entries -> {out} & {a.fig_dir}")


if __name__ == "__main__":
    main()
