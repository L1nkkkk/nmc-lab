"""Generate verified NSC 14 matplotlib summary figures and print exact consolidated tables from CSVs."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
FIGS = ROOT / "docs" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def load_csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / rel)


def fig1_ratio_phase_transition():
    beast = load_csv("nsc14-sweep-beast.csv")
    ww = load_csv("nsc14-sweep-whirlwind.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    variants = ["flat", "pn_flat", "sep", "pn_sep", "disp8", "pn_disp8"]
    colors = {
        "flat": "#7f8c8d", "pn_flat": "#95a5a6",
        "sep": "#2980b9", "pn_sep": "#1abc9c",
        "disp8": "#e67e22", "pn_disp8": "#d35400",
    }
    styles = {"flat": "--", "pn_flat": "-.", "sep": "-", "pn_sep": "-", "disp8": ":", "pn_disp8": "-"}
    markers = {"flat": "s", "pn_flat": "D", "sep": "o", "pn_sep": "^", "disp8": "v", "pn_disp8": "P"}

    for col, (df, title) in enumerate([(beast, "Beast (83.5k ref tris)"), (ww, "Whirlwind-4K (173.4k ref tris)")]):
        ax_d = axes[0, col]
        ax_a = axes[1, col]
        for v in variants:
            sub = df[df["mode"] == v].sort_values("ratio_target")
            if sub.empty:
                continue
            x = sub["ratio_actual"] * 100.0
            ax_d.plot(x, sub["worst_p99_ppm"], label=v, color=colors[v], linestyle=styles[v], marker=markers[v], lw=2)
            ax_a.plot(x, sub["worst_angle_deg"], label=v, color=colors[v], linestyle=styles[v], marker=markers[v], lw=2)
        ax_d.axhline(1000, color="#c0392b", linestyle="--", lw=1.3, label="1000 ppm Gate")
        ax_a.axhline(4.0, color="#c0392b", linestyle="--", lw=1.3, label="4.0 deg Gate")
        ax_d.set_yscale("log")
        ax_d.set_title(f"{title} — Worst Near-Field P99 Distance Error", fontsize=11, fontweight="bold")
        ax_d.set_ylabel("Worst Bidirectional P99 (ppm)")
        ax_d.grid(True, which="both", alpha=0.25)
        ax_a.set_title(f"{title} — Worst Mean Normal Angle Error", fontsize=11, fontweight="bold")
        ax_a.set_xlabel("Actual Base Carrier Triangle Ratio (%)")
        ax_a.set_ylabel("Worst Mean Normal Angle (deg)")
        ax_a.grid(True, alpha=0.25)
        if col == 0:
            ax_d.legend(fontsize=8.5, ncol=2)
    fig.suptitle("NSC 14 Phase-Transition: Planar vs PN-Triangle vs Neural (sep) vs Oracle (disp8)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGS / "nsc14_ratio_phase_transition.png")
    plt.close(fig)


def fig2_controls_and_conflict():
    # Consolidate Beast seed 17 baseline, explore v2, part2, himat
    b17_sc = load_csv("nsc14-beast-Beast-s17-20261222T081815Z/screen.csv")
    b17_sf = load_csv("nsc14-beast-Beast-s17-20261222T081815Z/surface.csv")
    b43_sc = load_csv("nsc14-beast-Beast-s43-20261222T092500Z/screen.csv")
    v2_sz = load_csv("nsc14-explore-beast-s17-v2/sizes.csv")
    v2_sf = load_csv("nsc14-explore-beast-s17-v2/surface.csv")
    v2_vw = load_csv("nsc14-explore-beast-s17-v2/views.csv")
    p2_sz = load_csv("nsc14-explore-beast-part2/sizes.csv")
    p2_sf = load_csv("nsc14-explore-beast-part2/surface.csv")
    p2_vw = load_csv("nsc14-explore-beast-part2/views.csv")

    # Left panel: Beast s17 + s43 gradient coupling comparison (p99 ppm vs min PBR ROI dB)
    # Right panel: Explore v2/part2 causal controls + PN-Triangle + Hybrid Repair
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))

    # Left: Base Beast modes s17 vs s43
    modes = ["flat", "sep", "stop", "split2", "balanced", "coupled", "joint", "disp8"]
    x = np.arange(len(modes))
    s17_ppm = [float(b17_sc.loc[b17_sc["mode"] == m, "near_worst_p99_ppm"].iloc[0]) for m in modes]
    s17_db = [float(b17_sc.loc[b17_sc["mode"] == m, "min_pbr_roi_db"].iloc[0]) for m in modes]
    ax1_r = ax1.twinx()
    b1 = ax1.bar(x - 0.18, s17_ppm, width=0.35, color="#3498db", label="Worst P99 (ppm) s17")
    b2 = ax1_r.bar(x + 0.18, s17_db, width=0.35, color="#2ecc71", label="Min PBR ROI (dB) s17")
    ax1.axhline(1000, color="#c0392b", linestyle="--", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, rotation=25)
    ax1.set_ylabel("Worst Near P99 Error (ppm)", color="#2980b9")
    ax1_r.set_ylabel("Min PBR ROI PSNR (dB)", color="#27ae60")
    ax1.set_title("Beast Baseline Modes (6.25% Carrier, Seed 17)", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)

    # Right: Causal controls + PN + Hybrid Pareto
    pts = []
    for label, sf_df, vw_df, sz_df, grp_col in [
        ("zero_low", v2_sf, v2_vw, v2_sz, "variant"),
        ("scrambled_uv", p2_sf, p2_vw, p2_sz, "variant"),
        ("misaligned_uv", v2_sf, v2_vw, v2_sz, "variant"),
        ("share_2ch", v2_sf, v2_vw, v2_sz, "variant"),
        ("pn_flat", v2_sf, v2_vw, v2_sz, "variant"),
        ("pn_sep", v2_sf, v2_vw, v2_sz, "variant"),
        ("pn_opt_r55_sep", v2_sf, v2_vw, v2_sz, "variant"),
        ("pn_disp8", v2_sf, v2_vw, v2_sz, "variant"),
        ("hybrid_patch", p2_sf, p2_vw, p2_sz, "variant"),
    ]:
        s_row = sf_df[sf_df["mode"] == label]
        worst_p99 = max(float(s_row["ref_to_rec_p99_ppm"].max()), float(s_row["rec_to_ref_p99_ppm"].max()))
        min_db = float(vw_df[vw_df["mode"] == label]["roi_psnr_db"].min())
        mb = float(sz_df[sz_df["variant"] == label]["bytes"].iloc[0]) / 1e6
        pts.append((label, mb, worst_p99, min_db))
    pts.append(("sep (baseline)", float(b17_sc.loc[b17_sc["mode"]=="sep", "stream_B"].iloc[0])/1e6,
                float(b17_sc.loc[b17_sc["mode"]=="sep", "near_worst_p99_ppm"].iloc[0]),
                float(b17_sc.loc[b17_sc["mode"]=="sep", "min_pbr_roi_db"].iloc[0])))

    offsets = {
        "pn_disp8": (8, -6),
        "hybrid_patch": (-85, 8),
        "pn_sep": (10, -2),
        "pn_opt_r55_sep": (10, -14),
        "share_2ch": (10, 6),
        "misaligned_uv": (10, -12),
        "sep (baseline)": (8, -4),
        "pn_flat": (-60, -14),
        "scrambled_uv": (-85, 6),
        "zero_low": (-70, 8),
    }
    for lbl, mb, ppm, db in pts:
        c = "#e74c3c" if "zero" in lbl or "scram" in lbl else ("#9b59b6" if "hybrid" in lbl else ("#16a085" if "pn_" in lbl else "#2980b9"))
        ax2.scatter(ppm, db, s=mb * 75, color=c, alpha=0.85, edgecolors="k", linewidths=0.7)
        ox, oy = offsets.get(lbl, (6, 4))
        ax2.annotate(f"{lbl} ({mb:.2f}MB)", (ppm, db), textcoords="offset points", xytext=(ox, oy), fontsize=7.8)
    ax2.axvline(1000, color="#c0392b", linestyle="--", lw=1.2)
    ax2.set_xlim(900, 2850)
    ax2.set_ylim(21.6, 26.85)
    ax2.set_xlabel("Worst Near-Field P99 Error (ppm) [lower is better]")
    ax2.set_ylabel("Min Close-Up PBR ROI PSNR (dB) [higher is better]")
    ax2.set_title("Beast Controls, PN-Triangle & Hybrid Repair (Bubble = Bytes)", fontsize=11, fontweight="bold")
    ax2.grid(True, alpha=0.25)

    fig.suptitle("NSC 14 Joint Gradient Conflict vs Causal Controls & Curved Subdivision", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGS / "nsc14_controls_and_conflict.png")
    plt.close(fig)


def fig3_4k_rate_distortion():
    hero_sz = load_csv("nsc14-hero-Whirlwind-4K-s17-20261222T083942Z/sizes.csv")
    hero_sc = load_csv("nsc14-hero-Whirlwind-4K-s17-20261222T083942Z/screen.csv")
    hero_vw = load_csv("nsc14-hero-Whirlwind-4K-s17-20261222T083942Z/gallery/views.csv")
    hm_sz = load_csv("nsc14-whirlwind-4k-himat-f2048/sizes.csv")
    hm_vw = load_csv("nsc14-whirlwind-4k-himat-f2048/views.csv")
    n13_vw = load_csv("nsc14-compare-nsc13-whirlwind/views.csv")
    aux_bc = load_csv("nsc14-hero-Whirlwind-4K-s17-20261222T083942Z/aux_bc.csv")

    # Whirlwind NSC13 byte totals from verified packages CSV
    nsc13_pkg = pd.read_csv(ROOT.parent / "nmc-lab" / "runs" / "nsc13-20261222T041000Z" / "metrics" / "whirlwind_packages.csv")
    n13_map = {r["name"]: float(r["ns13_total_B"]) / 1e6 for _, r in nsc13_pkg.iterrows()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5))

    # Rate-Distortion: X = Total MB, Y = plate ROI PBR PSNR & min ROI PBR PSNR
    points = []
    for m in ["sep", "joint", "disp8", "full"]:
        mb = float(hero_sc.loc[hero_sc["mode"] == m, "stream_B"].iloc[0]) / 1e6
        min_db = float(hero_sc.loc[hero_sc["mode"] == m, "min_pbr_roi_db"].iloc[0])
        plate_db = float(hero_vw[(hero_vw["mode"] == m) & (hero_vw["view"] == "plate") & (hero_vw["channel"] == "pbr")]["roi_psnr_db"].iloc[0])
        points.append((f"NSC14 hero {m} (f=1024)", mb, min_db, plate_db, "#2980b9"))

    hm_mb = float(hm_sz["bytes"].iloc[0]) / 1e6
    hm_min = float(hm_vw[hm_vw["channel"] == "pbr"]["roi_psnr_db"].min())
    hm_plate = float(hm_vw[(hm_vw["view"] == "plate") & (hm_vw["channel"] == "pbr")]["roi_psnr_db"].iloc[0])
    points.append(("NSC14 hi_mat (f=2048)", hm_mb, hm_min, hm_plate, "#8e44ad"))

    for key, n13_key, lbl, col in [
        ("RouteA_Q16_4096", "RouteA_Q16_4096", "NSC13 RouteA BC7", "#27ae60"),
        ("RouteB_Q16_s1_4096", "RouteB_Q16_s1_4096", "NSC13 RouteB s1 (1R)", "#e67e22"),
        ("RouteB_Q16_s2_4096", "RouteB_Q16_s2_4096", "NSC13 RouteB s2 (0.5R)", "#d35400"),
        ("RouteB_Q16_s4_4096", "RouteB_Q16_s4_4096", "NSC13 RouteB s4 (0.25R)", "#e74c3c"),
        ("RouteC_Q16_s1_4096", "RouteC_Q16_s1_4096", "NSC13 RouteC s1", "#c0392b"),
    ]:
        sub = n13_vw[(n13_vw["mode"] == key) & (n13_vw["channel"] == "pbr")]
        if sub.empty:
            continue
        min_db = float(sub["roi_psnr_db"].min())
        plate_db = float(sub[sub["view"] == "plate"]["roi_psnr_db"].iloc[0])
        mb = n13_map.get(n13_key, np.nan)
        points.append((lbl, mb, min_db, plate_db, col))

    rd_offsets = {
        "NSC14 hero sep (f=1024)": (8, -6),
        "NSC14 hero joint (f=1024)": (8, 4),
        "NSC14 hero disp8 (f=1024)": (-115, -4),
        "NSC14 hero full (f=1024)": (8, 2),
        "NSC14 hi_mat (f=2048)": (-35, -14),
        "NSC13 RouteA BC7": (-95, -14),
        "NSC13 RouteB s1 (1R)": (-115, -12),
        "NSC13 RouteC s1": (-95, 6),
        "NSC13 RouteB s2 (0.5R)": (8, -6),
        "NSC13 RouteB s4 (0.25R)": (8, -4),
    }
    for lbl, mb, min_db, plate_db, col in points:
        ax1.scatter(mb, min_db, color=col, s=75, marker="o", edgecolors="k", lw=0.7)
        ax1.scatter(mb, plate_db, color=col, s=55, marker="^", alpha=0.65)
        ax1.plot([mb, mb], [min_db, plate_db], color=col, lw=1.0, alpha=0.45)
        ox, oy = rd_offsets.get(lbl, (5, -8))
        ax1.annotate(lbl, (mb, min_db), textcoords="offset points", xytext=(ox, oy), fontsize=7.6)
    ax1.axhline(32.0, color="#c0392b", linestyle="--", lw=1.2, label="32 dB Quality Gate")
    ax1.set_xscale("log")
    ax1.set_xlim(30, 520)
    ax1.set_ylim(17.0, 50.0)
    ax1.set_xlabel("Archive Size (MB, log scale; circle=min ROI, triangle=plate ROI)")
    ax1.set_ylabel("3840x2160 Close-Up PBR ROI PSNR (dB)")
    ax1.set_title("Whirlwind-4K Rate-Distortion: NSC 14 vs NSC 13", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right: Aux PNG vs BC4/BC7 + Size breakdown stacked bars for Whirlwind-4K
    names = ["Hero sep\n(PNG aux)", "Hero sep\n(BC4/BC7 aux)", "hi_mat f=2048\n(PNG aux)", "NSC13 RouteB s2\n(0.5R ex-aux)", "NSC13 RouteA\n(BC7 ex-aux)"]
    raw_aux_mb = float(hero_sz.loc[hero_sz["variant"]=="sep", "aux"].iloc[0]) / 1e6
    bc_aux_mb = float(aux_bc["bc_zstd_B"].sum()) / 1e6
    sep_base_rig_mb = (float(hero_sz.loc[hero_sz["variant"]=="sep", "base"].iloc[0]) + float(hero_sz.loc[hero_sz["variant"]=="sep", "rig"].iloc[0])) / 1e6
    sep_net_mb = float(hero_sz.loc[hero_sz["variant"]=="sep", "net"].iloc[0]) / 1e6
    hm_net_mb = float(hm_sz["net"].iloc[0]) / 1e6
    hm_br_mb = (float(hm_sz["base"].iloc[0]) + float(hm_sz["rig"].iloc[0])) / 1e6

    rb2_row = nsc13_pkg[nsc13_pkg["name"] == "RouteB_Q16_s2_4096"].iloc[0]
    ra_row = nsc13_pkg[nsc13_pkg["name"] == "RouteA_Q16_4096"].iloc[0]
    rb2_geo = (float(rb2_row["pos_idx_B"]) + float(rb2_row["inv_attrs_skin_anim_B"]) + float(rb2_row["repair_B"])) / 1e6
    ra_geo = (float(ra_row["pos_idx_B"]) + float(ra_row["inv_attrs_skin_anim_B"]) + float(ra_row["repair_B"])) / 1e6
    geo_rig = [sep_base_rig_mb, sep_base_rig_mb, hm_br_mb, rb2_geo, ra_geo]
    tex_net = [sep_net_mb, sep_net_mb, hm_net_mb, float(rb2_row["ns13_total_B"])/1e6 - rb2_geo, float(ra_row["ns13_total_B"])/1e6 - ra_geo]
    aux_arr = [raw_aux_mb, bc_aux_mb, raw_aux_mb, 0.0, 0.0]

    xi = np.arange(len(names))
    ax2.bar(xi, geo_rig, label="Base Mesh + Rig (MB)", color="#34495e")
    ax2.bar(xi, tex_net, bottom=geo_rig, label="Neural Net / FNTC / BC7 PBR (MB)", color="#3498db")
    ax2.bar(xi, aux_arr, bottom=np.array(geo_rig) + np.array(tex_net), label="Aux AO/Emissive Maps (MB)", color="#e67e22")
    for idx in range(len(names)):
        tot = geo_rig[idx] + tex_net[idx] + aux_arr[idx]
        ax2.text(idx, tot + 5, f"{tot:.1f} MB", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xi)
    ax2.set_xticklabels(names, fontsize=8.5)
    ax2.set_ylim(0, 445)
    ax2.set_ylabel("Archive Size (MB)")
    ax2.set_title("Whirlwind-4K Payload Breakdown & Aux BC4/BC7 Savings", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGS / "nsc14_4k_rate_distortion_vs_nsc13.png")
    plt.close(fig)


def fig4_gpu_pipeline_profile():
    st = load_csv("nsc14-stage-profile.csv")
    sh = load_csv("nsc14-shader-bench.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # Left: Cold-load stage breakdown (stacked bars, log/ms)
    labels = [f"{r['asset']}\n({r['archive']})" for _, r in st.iterrows()]
    xi = np.arange(len(labels))
    cols = ["io_unpack_ms", "base_subdiv_ms", "cuda_geo_disp_ms", "guard_deform_ms", "pytorch_bake_ms", "gl_upload_ms"]
    nice = ["IO + Zstd", "Meshopt + Subdiv", "CUDA Geo Disp", "Guard + Deform", "PyTorch Bake", "GL Upload + Mips"]
    palette = ["#95a5a6", "#3498db", "#1abc9c", "#f39c12", "#e74c3c", "#8e44ad"]
    bottom = np.zeros(len(labels))
    for c, nm, pcol in zip(cols, nice, palette):
        vals = st[c].to_numpy(dtype=float) / 1000.0
        ax1.bar(xi, vals, bottom=bottom, label=nm, color=pcol)
        bottom += vals
    for idx, tot in enumerate(bottom):
        ax1.text(idx, tot + 0.15, f"{tot*1000:.0f} ms", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(xi)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Cold Load Time (seconds)")
    ax1.set_title("Cold Asset Load Pipeline Breakdown (RTX 5060 Ti)", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    # Right: GLSL 4.30 Compute Shader vs PyTorch CUDA Bake Speedup (sep.n14)
    sh_sep = sh[sh["archive"] == "sep.n14"].reset_index(drop=True)
    # Match pytorch_bake_ms from st_sep
    asset_names = ["Beast (1024²×1)", "Whirlwind-4K (4096²×9)", "FireDragon (1024²×3)"]
    py_bake = [
        float(st[(st["asset"]=="Beast") & (st["archive"]=="sep.n14")]["pytorch_bake_ms"].iloc[0]),
        float(st[(st["asset"]=="Whirlwind-4K") & (st["archive"]=="sep.n14")]["pytorch_bake_ms"].iloc[0]),
        float(st[(st["asset"]=="FireDragon") & (st["archive"]=="sep.n14")]["pytorch_bake_ms"].iloc[0]),
    ]
    cs_bake = [float(r["mat_all_cs_p50_ms"]) for _, r in sh_sep.iterrows()]
    cs_disp = [float(r["disp_cs_p50_ms"]) for _, r in sh_sep.iterrows()]

    xj = np.arange(len(asset_names))
    w = 0.27
    ax2.bar(xj - w, py_bake, width=w, label="PyTorch CUDA Material Bake (ms)", color="#e74c3c")
    ax2.bar(xj, cs_bake, width=w, label="GLSL 4.30 Compute Shader Bake (ms)", color="#2ecc71")
    ax2.bar(xj + w, cs_disp, width=w, label="GLSL 4.30 Compute Shader Geo Disp (ms)", color="#3498db")
    ax2.set_yscale("log")
    ax2.set_ylim(0.5, 16000)
    for idx in range(len(xj)):
        sp = py_bake[idx] / cs_bake[idx]
        ax2.text(idx, max(py_bake[idx], cs_bake[idx]) * 1.15, f"{sp:.1f}x\nfaster", ha="center", fontsize=8.5, fontweight="bold", color="#27ae60")
    ax2.set_xticks(xj)
    ax2.set_xticklabels(asset_names, fontsize=9)
    ax2.set_ylabel("GPU Kernel Latency (ms, log scale)")
    ax2.set_title("Native GLSL 4.30 Compute Shader vs PyTorch CUDA Bake", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGS / "nsc14_gpu_pipeline_profile.png")
    plt.close(fig)


def print_digest():
    print("=== HELD-OUT SUMMARY ===")
    for name, folder in [
        ("FireDragon", "nsc14-held-FireDragon-s17"),
        ("SWAT-strict", "nsc14-held-SWAT-strict-s17"),
        ("SWAT-perm", "nsc14-held-SWAT-perm-s17"),
        ("WarriorGirl-strict", "nsc14-held-WarriorGirl-strict-s17"),
        ("WarriorGirl-perm", "nsc14-held-WarriorGirl-perm-s17"),
    ]:
        sz = load_csv(f"{folder}/sizes.csv")
        sf = load_csv(f"{folder}/surface.csv")
        vw = load_csv(f"{folder}/gallery/views.csv")
        print(f"\n--- {name} ---")
        for _, r in sz.iterrows():
            m = r["variant"]
            sub_sf = sf[(sf["mode"] == m) & (sf["level"] == (0 if m == "full" else 2))]
            sub_vw = vw[(vw["mode"] == m) & (vw["channel"] == "pbr")]
            sub_tex = vw[(vw["mode"] == m) & (vw["channel"] == "tex_only")]
            if sub_sf.empty:
                print(f"  {m:10s}: bytes={int(r['bytes']):,} base={int(r['base']):,} net={int(r['net']):,} | GUARD_FAILED_AT_DECODE")
                continue
            r2c = float(sub_sf["ref_to_rec_p99_ppm"].max())
            c2r = float(sub_sf["rec_to_ref_p99_ppm"].max())
            ang = float(sub_sf["ref_to_rec_angle_mean"].max())
            rev = int(sub_sf["raw_object_reversed"].max())
            min_pbr = float(sub_vw["roi_psnr_db"].min())
            min_tex = float(sub_tex["roi_psnr_db"].min())
            print(f"  {m:10s}: bytes={int(r['bytes']):10,d} base={int(r['base']):7,d} net={int(r['net']):9,d} aux={int(r['aux']):9,d} | r2c={r2c:8.1f} c2r={c2r:8.1f} ang={ang:5.2f} rev={rev:4d} | min_pbr={min_pbr:5.2f} dB min_tex={min_tex:5.2f} dB")

    print("\n=== BASELINE RUN14 SUMMARY ===")
    for title, p in [
        ("Beast s17", "nsc14-beast-Beast-s17-20261222T081815Z"),
        ("Beast s43", "nsc14-beast-Beast-s43-20261222T092500Z"),
        ("Whirlwind Pilot", "nsc14-pilot-Whirlwind-4K-s17-20261222T083001Z"),
        ("Whirlwind Hero 4K", "nsc14-hero-Whirlwind-4K-s17-20261222T083942Z"),
    ]:
        print(f"\n--- {title} ---")
        sz = load_csv(f"{p}/sizes.csv")
        sf = load_csv(f"{p}/surface.csv")
        sc = load_csv(f"{p}/screen.csv")
        vw = load_csv(f"{p}/gallery/views.csv")
        cf = load_csv(f"{p}/cuda_forward.csv")
        for _, r in sc.iterrows():
            m = r["mode"]
            lv = 0 if m == "full" else 2
            s = sf[(sf["mode"] == m) & (sf["level"] == lv)]
            szr = sz[sz["variant"] == m].iloc[0]
            tex_sub = vw[(vw["mode"] == m) & (vw["channel"] == "tex_only")]
            min_tex = float(tex_sub["roi_psnr_db"].min()) if not tex_sub.empty else np.nan
            cdisp = cf[(cf["mode"] == m) & (cf["task"] == "displacement") & (cf["lod"] == 2)]
            cmat = cf[(cf["mode"] == m) & (cf["task"] == "material_random")]
            d_ms = float(cdisp["p50_ms"].iloc[0]) if not cdisp.empty else 0.0
            m_ms = float(cmat["p50_ms"].iloc[0]) if not cmat.empty else 0.0
            print(
                f"  {m:10s}: bytes={int(r['stream_B']):10,d} base={int(szr['base']):7,d} net={int(szr['net']):9,d} rig={int(szr['rig']):7,d} aux={int(szr['aux']):9,d} | "
                f"r2c={s['ref_to_rec_p99_ppm'].max():8.2f} c2r={s['rec_to_ref_p99_ppm'].max():8.2f} ang={s['ref_to_rec_angle_mean'].max():5.2f} rev={int(s['raw_object_reversed'].max()):4d} damp={int(s['damped'].max()):5d} | "
                f"min_pbr={r['min_pbr_roi_db']:5.2f} min_tex={min_tex:5.2f} | bake={s['bake_ms'].mean():6.1f}ms geo={s['geometry_and_load_ms'].mean():6.1f}ms | fw_d={d_ms:.3f}ms fw_m={m_ms:.3f}ms"
            )

    print("\n=== EXPLORE V2 / PART2 / BEAST HIMAT ===")
    for title, p in [
        ("Explore v2", "nsc14-explore-beast-s17-v2"),
        ("Part2", "nsc14-explore-beast-part2"),
        ("Beast HiMat", "nsc14-beast-himat-s17"),
    ]:
        print(f"\n--- {title} ---")
        sz = load_csv(f"{p}/sizes.csv")
        sf = load_csv(f"{p}/surface.csv")
        vw = load_csv(f"{p}/views.csv")
        for _, r in sz.iterrows():
            m = r["variant"]
            s = sf[sf["mode"] == m]
            vp = vw[(vw["mode"] == m) & (vw["channel"] == "pbr")]
            vt = vw[(vw["mode"] == m) & (vw["channel"] == "tex_only")]
            m_tex = float(vt["roi_psnr_db"].min()) if not vt.empty else np.nan
            rev_col = "raw_object_reversed" if "raw_object_reversed" in s.columns else "raw_reversed"
            print(
                f"  {m:14s}: bytes={int(r['bytes']):9,d} base={int(r['base']):6,d} net={int(r['net']):7,d} disp={int(r['disp']):6,d} patch={int(r['patch']):6,d} | "
                f"r2c={s['ref_to_rec_p99_ppm'].max():7.2f} c2r={s['rec_to_ref_p99_ppm'].max():7.2f} ang={s['ref_to_rec_angle_mean'].max():5.2f} rev={int(s[rev_col].max()):4d} | "
                f"min_pbr={vp['roi_psnr_db'].min():5.2f} max_pbr={vp['roi_psnr_db'].max():5.2f} min_tex={m_tex:5.2f}"
            )

    print("\n=== COMPARE NSC 13 SUMMARY ===")
    for title, p in [("Beast vs NSC13", "nsc14-compare-nsc13-beast"), ("Whirlwind vs NSC13", "nsc14-compare-nsc13-whirlwind")]:
        print(f"\n--- {title} ---")
        vw = load_csv(f"{p}/views.csv")
        sf = load_csv(f"{p}/surface.csv")
        for m in vw["mode"].unique():
            s = sf[sf["mode"] == m]
            vp = vw[(vw["mode"] == m) & (vw["channel"] == "pbr")]
            r2c = float(s["ref_to_rec_p99_ppm"].max()) if not s.empty else np.nan
            c2r = float(s["rec_to_ref_p99_ppm"].max()) if not s.empty else np.nan
            print(f"  {m:24s}: r2c={r2c:7.2f} c2r={c2r:7.2f} | min_pbr={vp['roi_psnr_db'].min():5.2f} max_pbr={vp['roi_psnr_db'].max():5.2f} | min_ec={vp['roi_edge_corr'].min():.3f}")

    print("\n=== ANIM 60-FRAME SUMMARY ===")
    for rel in ["nsc14-anim-beast.csv", "nsc14-anim-whirlwind.csv", "nsc14-anim-dragon.csv"]:
        df = load_csv(rel)
        for arch in df["archive"].unique():
            sub = df[df["archive"] == arch]
            kd = sub.dropna(subset=["key_r2c_p99_ppm"])
            print(
                f"  {sub['asset'].iloc[0]:12s} {arch:18s}: pairs={int(sub['seam_pairs'].iloc[0]):5d} max_seam={sub['max_seam_gap_ppm'].max():6.3f}ppm | "
                f"lod01={sub['lod0_vs_lod1_carrier_pop_ppm'].max():.3f} lod12={sub['lod1_vs_lod2_carrier_pop_ppm'].max():7.2f} | "
                f"key_r2c_max={kd['key_r2c_p99_ppm'].max():7.1f} key_c2r_max={kd['key_c2r_p99_ppm'].max():7.1f} key_ang_max={kd['key_angle_mean'].max():5.2f}"
            )


if __name__ == "__main__":
    fig1_ratio_phase_transition()
    fig2_controls_and_conflict()
    fig3_4k_rate_distortion()
    fig4_gpu_pipeline_profile()
    print_digest()
    print("\nAll 4 figures saved to", FIGS)
