"""Stage 6: Generate Publication Charts, Visual Comparison Grids, Offline HTML Summary & Repo Results CSVs."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


REPO = Path(__file__).resolve().parents[2]
RUN_DIR = REPO / "runs/nsc13-20261222T041000Z"
M_DIR = RUN_DIR / "metrics"
FIG_DOCS = REPO / "docs/figures/nsc13"
RES_DIR = REPO / "experiments/nsc13/results"
HTML_DIR = RUN_DIR / "report"


def _load(name: str) -> pd.DataFrame | None:
    p = M_DIR / name
    return pd.read_csv(p) if p.exists() else None


def make_rd_chart(df_pkg: pd.DataFrame, df_old: pd.DataFrame | None, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    styles = {
        "A": ("#1f77b4", "s-", "Route A (Trad + BC7/BC5)"),
        "B": ("#ff7f0e", "o--", "Route B (Trad + FNTC)"),
        "C": ("#2ca02c", "o-", "Route C (NSC12 + FNTC)"),
        "D1": ("#d62728", "^-", "New-D1 (GeoGuided FNTC)"),
        "D2": ("#9467bd", "D-", "New-D2 (GeoCond FNTC)"),
    }
    for ax, ycol, ylabel in [
        (axes[0], "tex_area_psnr_8ch_db", "Area-Weighted Valid-UV 8ch PSNR (dB)"),
        (axes[1], "render_all_psnr_db", "3D PBR Multi-Pose/Cam Render PSNR (dB)"),
    ]:
        for res in (512, 1024, 2048, 4096):
            sub_r = df_pkg[df_pkg["res"] == res]
            for rkey, (col, fmt, lbl) in styles.items():
                sub = sub_r[sub_r["route"] == rkey].sort_values("ns13_total_B")
                if sub.empty:
                    continue
                ax.plot(
                    sub["ns13_total_B"] / 1e6, sub[ycol],
                    fmt, color=col, linewidth=1.8, markersize=5.5,
                    label=lbl if res == 1024 else None, alpha=0.9,
                )
                if rkey in ("A", "C"):
                    for _, row in sub.iterrows():
                        if rkey == "A" or row["name"].endswith(f"s1_{res}"):
                            ax.annotate(f"{res}", (row["ns13_total_B"] / 1e6, row[ycol]), fontsize=7.5, xytext=(3, 3), textcoords="offset points", color=col)
        if df_old is not None and ycol == "tex_area_psnr_8ch_db":
            ax.axhline(float(df_old["ceil_psnr_8ch_db"].mean()), color="#7f7f7f", linestyle=":", linewidth=1.8, label="Old-D (Vertex-Baked Ceiling)")
        ax.set_xscale("log")
        ax.set_xlabel("Complete Single-File .ns13 Package Size (MB, log scale)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_title("UV Material Quality vs Complete Package Size (512²–4096²)")
    axes[1].set_title("3D PBR Render Quality vs Complete Package Size (512²–4096²)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_attribution_chart(df_pkg: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=160)
    for ax, res in zip(axes, (1024, 4096)):
        sub = df_pkg[(df_pkg["res"] == res) & (df_pkg["route"].isin(["A", "B", "C", "D1", "D2"]))]
        if sub.empty:
            continue
        # Keep key representative packages at each res
        keep = [n for n in sub["name"] if ("RouteA_" in n or "_s1_" in n or "_s2_" in n or "GeoGuided_mid" in n or "GeoCond" in n)]
        sub = sub[sub["name"].isin(keep)].copy()
        labels = [n.replace(f"_{res}", "").replace("_Q16", "") for n in sub["name"]]
        pos_idx = sub["pos_idx_B"].values / 1e6
        inv_b = sub["inv_attrs_skin_anim_B"].values / 1e6
        tex_other = np.maximum(sub["ns13_total_B"].values - sub["pos_idx_B"].values - sub["inv_attrs_skin_anim_B"].values, 0) / 1e6
        x = np.arange(len(labels))
        ax.bar(x, pos_idx, label="Mesh Pos+Idx", color="#2ca02c")
        ax.bar(x, inv_b, bottom=pos_idx, label="Inv Attrs/Skin/Anim", color="#7f7f7f")
        ax.bar(x, tex_other, bottom=pos_idx + inv_b, label="Textures+Aux+Container", color="#1f77b4")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
        ax.set_ylabel("Package Size (MB)")
        ax.set_title(f"Complete .ns13 Byte Attribution @ {res}×{res}")
        ax.grid(True, axis="y", alpha=0.25)
        for xi, tot in zip(x, sub["ns13_total_B"].values / 1e6):
            ax.text(xi, tot + max(tot * 0.02, 0.05), f"{tot:.2f} MB", ha="center", va="bottom", fontsize=7.5)
    axes[0].legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_joint_controls_chart(df_d2: pd.DataFrame | None, df_d1: pd.DataFrame | None, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=160)
    if df_d2 is not None and not df_d2.empty:
        piv = df_d2.pivot(index="variant", columns="slot", values="psnr_valid")
        order = [v for v in ["LinearGeo", "ZeroGeo_linear", "ShuffledGeo_linear", "IndepMatched_linear", "GeoCond_linear", "ZeroGeo_mlp16", "ShuffledGeo_mlp16", "IndepMatched_mlp16", "GeoCond_mlp16"] if v in piv.index]
        piv = piv.loc[order]
        piv.plot(kind="bar", ax=axes[0], width=0.75)
        axes[0].set_title("New-D2 (GeoCondFNTC) Causal Controls @ 1024² (Valid-UV PSNR)")
        axes[0].set_ylabel("Valid-UV 8ch PSNR (dB)")
        axes[0].tick_params(axis="x", rotation=30, labelsize=8)
        axes[0].grid(True, axis="y", alpha=0.25)
    if df_d1 is not None and not df_d1.empty:
        x = np.arange(len(df_d1))
        axes[1].bar(x - 0.18, df_d1["area_w_psnr_db"], width=0.35, label="Area-Weighted Valid PSNR", color="#d62728")
        axes[1].bar(x + 0.18, df_d1["slot_mean_psnr_db"], width=0.35, label="Slot-Mean Valid PSNR", color="#ff7f0e")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(df_d1["allocator"], fontsize=9)
        axes[1].set_ylim(max(20.0, float(df_d1["area_w_psnr_db"].min()) - 2.0), float(df_d1[["area_w_psnr_db", "slot_mean_psnr_db"]].max().max()) + 1.5)
        axes[1].set_ylabel("PSNR (dB)")
        axes[1].set_title("New-D1 Equal-Budget Allocation (9 PBR Slots @ 1024²)")
        axes[1].legend(fontsize=8.5)
        axes[1].grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_gpu_chart(df_geom: pd.DataFrame | None, df_pbr: pd.DataFrame | None, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    if df_geom is not None and not df_geom.empty:
        x = np.arange(len(df_geom))
        axes[0].bar(x, df_geom["decode_p50_ms"], label="CPU Decode (ms)", color="#1f77b4")
        axes[0].bar(x, df_geom["upload_p50_ms"], bottom=df_geom["decode_p50_ms"], label="VBO/IBO Upload (ms)", color="#ff7f0e")
        axes[0].bar(x, df_geom["gpu_draw_p50_ms"], bottom=df_geom["decode_p50_ms"] + df_geom["upload_p50_ms"], label="GL_TIME_ELAPSED Draw (ms)", color="#2ca02c")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(df_geom["lane"], rotation=20, ha="right", fontsize=8.5)
        axes[0].set_ylabel("Latency (ms, P50 across 35 reps)")
        axes[0].set_title("RTX 5060 Ti Matched 4-Lane Geometry Load-to-Draw (173k F)")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, axis="y", alpha=0.25)
    if df_pbr is not None and not df_pbr.empty:
        sub = df_pbr[(df_pbr["tex_res"] == 4096) & (df_pbr["fb"] == "1920x1080")]
        if sub.empty:
            sub = df_pbr[df_pbr["fb"] == "1920x1080"]
        if not sub.empty:
            piv = sub.pivot(index="view", columns="route", values="gpu_frame_p50_ms")
            piv.plot(kind="bar", ax=axes[1], width=0.75)
            axes[1].set_title("RTX 5060 Ti Native PBR Frame Time @ 1920×1080 (GL_TIME_ELAPSED P50)")
            axes[1].set_ylabel("GPU Frame Time (ms)")
            axes[1].set_ylim(0, float(piv.max().max()) * 1.28)
            axes[1].legend(fontsize=8, ncol=2, loc="upper center")
            axes[1].tick_params(axis="x", rotation=15, labelsize=8.5)
            axes[1].grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_visual_comparison_sheet(render_dir: Path, out_path: Path):
    """Build crisp multi-panel comparison PNG + 5x error heatmaps for key Whirlwind-4K views."""
    views = [
        ("bind", "front_full", "key_fill", "Bind Front Full (4K)"),
        ("anim25", "arm_closeup", "key_fill", "Anim25 Arm Closeup (4K)"),
        ("bind", "head_grazing", "grazing_rim", "Bind Head Grazing (4K)"),
    ]
    models = [
        ("GT_4K", "GT 4K Ref"),
        ("RouteA_Q16_4096", "Route A (BC7+BC5)"),
        ("RouteC_Q16_s1_4096", "Route C (FNTC 1R)"),
        ("RouteC_Q16_s2_4096", "Route C (FNTC 0.5R)"),
        ("RouteD1_GeoGuided_mid_4096", "New-D1 (GeoGuided)"),
    ]
    tile = 320
    pad_t = 34
    cols = len(models) + 1  # +1 for 5x error map of Route C 1R vs GT
    rows = len(views)
    canvas = Image.new("RGB", (cols * tile, rows * (tile + pad_t)), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for r_i, (pose, cam, light, vtitle) in enumerate(views):
        y0 = r_i * (tile + pad_t)
        gt_p = render_dir / f"GT_4K_{pose}_{cam}_{light}.png"
        gt_arr = np.asarray(Image.open(gt_p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), dtype=np.float32) if gt_p.exists() else None
        for c_i, (pref, mlbl) in enumerate(models):
            x0 = c_i * tile
            fp = render_dir / f"{pref}_{pose}_{cam}_{light}.png"
            if fp.exists():
                im = Image.open(fp).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + pad_t))
            draw.text((x0 + 8, y0 + 8), f"{mlbl} | {vtitle[:16]}", fill=(235, 240, 245))
        # Error heatmap for RouteC 1R vs GT (x6 amplified)
        rc_p = render_dir / f"RouteC_Q16_s1_4096_{pose}_{cam}_{light}.png"
        if gt_arr is not None and rc_p.exists():
            rc_arr = np.asarray(Image.open(rc_p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), dtype=np.float32)
            err = np.clip(np.abs(gt_arr - rc_arr).mean(axis=2) * 6.0 / 255.0, 0.0, 1.0)
            cmap = (plt.cm.inferno(err)[..., :3] * 255.0).astype(np.uint8)
            x0 = len(models) * tile
            canvas.paste(Image.fromarray(cmap), (x0, y0 + pad_t))
            draw.text((x0 + 8, y0 + 8), "6x |RouteC 1R - GT|", fill=(255, 220, 140))

    canvas.save(out_path)


def make_heldout_chart(df_held: pd.DataFrame | None, out_path: Path):
    if df_held is None or df_held.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=160)
    keep = df_held[df_held["route"].isin(["A", "B_s1", "C_s1", "C_s2", "D2"])]
    piv_b = keep.pivot(index="asset", columns="route", values="ns13_total_B") / 1e6
    piv_b.plot(kind="bar", ax=axes[0], width=0.75)
    axes[0].set_title("Held-Out Rigged Assets: Complete .ns13 Package Size (1024²)")
    axes[0].set_ylabel("Size (MB)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(True, axis="y", alpha=0.25)

    piv_q = keep.pivot(index="asset", columns="route", values="render_all_psnr_db")
    piv_q.plot(kind="bar", ax=axes[1], width=0.75)
    axes[1].set_title("Held-Out Rigged Assets: 3D PBR Render PSNR (vs 4K GT)")
    axes[1].set_ylabel("3D Render PSNR (dB)")
    axes[1].set_ylim(0, float(piv_q.max().max()) * 1.22)
    axes[1].legend(fontsize=8, ncol=3, loc="upper center")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_heldout_visuals(h_dir: Path, out_path: Path):
    """Build FireDragon & Beast visual comparison + 6x diff (highlighting Beast GeoCond multi-slot failure)."""
    rows = [
        ("FireDragon", "bind", "front_full", "key_fill"),
        ("Beast", "anim25", "front_full", "key_fill"),
    ]
    models = [("RouteA_1024", "Route A (BC7+BC5)"), ("RouteC_s1_1024", "Route C (FNTC 1R)"), ("RouteD2_1024", "Route D2 (GeoCond)")]
    tile = 320
    pad_t = 32
    canvas = Image.new("RGB", ((len(models) + 1) * tile, len(rows) * (tile + pad_t)), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for r_i, (asset, pose, cam, light) in enumerate(rows):
        y0 = r_i * (tile + pad_t)
        ra_arr = None
        d2_arr = None
        for c_i, (suf, lbl) in enumerate(models):
            x0 = c_i * tile
            fp = h_dir / f"{asset}_{suf}_{pose}_{cam}_{light}.png"
            if fp.exists():
                im = Image.open(fp).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + pad_t))
                if suf == "RouteA_1024":
                    ra_arr = np.asarray(im, dtype=np.float32)
                elif suf == "RouteD2_1024":
                    d2_arr = np.asarray(im, dtype=np.float32)
            draw.text((x0 + 8, y0 + 8), f"{asset} | {lbl}", fill=(235, 240, 245))
        if ra_arr is not None and d2_arr is not None:
            err = np.clip(np.abs(ra_arr - d2_arr).mean(axis=2) * 6.0 / 255.0, 0.0, 1.0)
            cmap = (plt.cm.inferno(err)[..., :3] * 255.0).astype(np.uint8)
            x0 = len(models) * tile
            canvas.paste(Image.fromarray(cmap), (x0, y0 + pad_t))
            draw.text((x0 + 8, y0 + 8), f"{asset} | 6x |D2 - RouteA|", fill=(255, 220, 140))
    canvas.save(out_path)


def main():
    FIG_DOCS.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)

    # Copy lightweight CSVs into repo experiments/nsc13/results/
    for csv_p in sorted(M_DIR.glob("*.csv")):
        shutil.copy2(csv_p, RES_DIR / csv_p.name)

    df_pkg = _load("whirlwind_packages.csv")
    df_old = _load("old_d_ceiling.csv")
    df_d2 = _load("joint_d2_controls.csv")
    df_d1 = _load("joint_d1_alloc.csv")
    df_geom_gpu = _load("gpu_geom_lanes.csv")
    df_pbr_gpu = _load("gpu_pbr_timings.csv")
    df_held = _load("heldout_packages.csv")

    if df_pkg is not None:
        make_rd_chart(df_pkg, df_old, FIG_DOCS / "fig1_rd_curves.png")
        make_attribution_chart(df_pkg, FIG_DOCS / "fig2_byte_attribution.png")
    make_joint_controls_chart(df_d2, df_d1, FIG_DOCS / "fig3_joint_controls.png")
    make_gpu_chart(df_geom_gpu, df_pbr_gpu, FIG_DOCS / "fig4_gpu_rtx5060ti.png")
    make_heldout_chart(df_held, FIG_DOCS / "fig5_heldout_assets.png")
    ren_dir = RUN_DIR / "figures/campaign_renders"
    if ren_dir.exists():
        make_visual_comparison_sheet(ren_dir, FIG_DOCS / "fig6_visual_comparisons.png")
    h_dir = RUN_DIR / "figures/heldout_renders"
    if h_dir.exists():
        make_heldout_visuals(h_dir, FIG_DOCS / "fig7_heldout_renders.png")

    # Copy generated figures to runs/.../report/ for self-contained offline HTML
    for fp in FIG_DOCS.glob("*.png"):
        shutil.copy2(fp, HTML_DIR / fp.name)

    html = ["<html><head><meta charset='utf-8'><title>NSC 13 Research Report</title></head><body style='font-family:sans-serif;max-width:1100px;margin:auto;padding:24px'>"]
    html.append("<h1>NSC 13 Autonomous Research Report (Windows + RTX 5060 Ti 16GB)</h1>")
    for fp in sorted(HTML_DIR.glob("*.png")):
        html.append(f"<h2>{fp.stem}</h2><img src='{fp.name}' style='max-width:100%;border:1px solid #ccc'/>")
    html.append("</body></html>")
    (HTML_DIR / "index.html").write_text("\n".join(html), encoding="utf-8")
    print("[StageReport] Generated figures, results CSVs, and offline HTML cleanly.", flush=True)


if __name__ == "__main__":
    main()
