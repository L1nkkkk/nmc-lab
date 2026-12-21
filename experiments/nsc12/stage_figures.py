"""Generate publication-grade matplotlib figures from verified NSC 12 CSV metrics."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_all_figures(run_dir: Path) -> list[str]:
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    m_dir = run_dir / "metrics"
    created: list[str] = []

    plt.rcParams.update({
        "figure.dpi": 140,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
    })

    streams = _load_csv(m_dir / "streams.csv")
    dep = _load_csv(m_dir / "dependency.csv")
    ra = _load_csv(m_dir / "random_access.csv")
    rt = _load_csv(m_dir / "runtime.csv")
    cvg = _load_csv(m_dir / "cpu_vs_gpu.csv")
    lrn = _load_csv(m_dir / "learning.csv")
    geom = _load_csv(m_dir / "geometry.csv")
    full_a = _load_csv(m_dir / "full_asset.csv")
    lod = _load_csv(m_dir / "lod_streaming.csv")

    # 1. Fig 1: Bytes per vertex vs First-Draw & Kernel Latency (RTX 5060 Ti)
    if rt and cvg and streams:
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.5))
        s_map = {(r["asset"], r["tag"]): float(r["bpv_total"]) for r in streams}
        cvg_map = {r["asset"]: r for r in cvg}
        for variant, label, mk in (
            ("aabb_raw_B64", "GPU Local-AABB B64", "o"),
            ("bmp_B256_L4", "GPU Bounded-MPara L4", "s"),
            ("bmp_B256_L8", "GPU Bounded-MPara L8", "^"),
            ("bmp_B256_L16", "GPU Bounded-MPara L16", "D"),
        ):
            xs, y_kern, y_first = [], [], []
            for r in rt:
                if r["variant"] == variant and int(r["wg"]) == 256:
                    a = r["asset"]
                    if (a, variant) in s_map:
                        xs.append(s_map[(a, variant)])
                        y_kern.append(float(r["gpu_kernel_p50_ms"]))
                        y_first.append(float(r["first_draw_ms"]))
            if xs:
                ax[0].scatter(xs, y_kern, marker=mk, s=55, label=label, alpha=0.88)
                ax[1].scatter(xs, y_first, marker=mk, s=55, label=label, alpha=0.88)

        # Add C++ meshopt baseline on right panel (first_draw)
        mo_x, mo_y = [], []
        for a, r in cvg_map.items():
            # best mo zstd bpv or mo_raw_none
            k = (a, "mo_gate_f_zstd") if (a, "mo_gate_f_zstd") in s_map else (a, "mo_raw_zstd")
            if k in s_map:
                mo_x.append(s_map[k])
                mo_y.append(float(r["mo_cpp_first_draw_p50_ms"]))
        if mo_x:
            ax[1].scatter(mo_x, mo_y, marker="X", s=70, color="black", label="CPU meshopt C++ + Upload + Draw")

        ax[0].set_yscale("log"); ax[1].set_yscale("log")
        ax[0].set_xlabel("Total Disk Bits/Bytes per Vertex (bpv)"); ax[0].set_ylabel("GPU Decode Kernel P50 (ms)")
        ax[0].set_title("GPU Compute Kernel Latency vs Bitstream Cost (RTX 5060 Ti)")
        ax[1].set_xlabel("Total Disk Bytes per Vertex (bpv)"); ax[1].set_ylabel("End-to-End First-Draw (ms)")
        ax[1].set_title("Cold Upload+Decode+Draw vs Native C++ meshopt")
        ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
        fig.tight_layout()
        p = fig_dir / "fig1_bytes_vs_gpu_pareto.png"
        fig.savefig(p); plt.close(fig); created.append(p.name)

    # 2. Fig 2: Per-Asset Byte Gain vs Best Traditional meshopt_v1 (Dev vs Unseen)
    if streams:
        by_a = {}
        splits = {}
        for r in streams:
            a = r["asset"]; splits[a] = r["split"]
            by_a.setdefault(a, {})[r["tag"]] = int(r["total_B"])
        n1_best = {}
        for r in lrn:
            if r["method"] == "N1_mlp_cross_single" and r["arch"] == "h32l2" and r["wt_dtype"] == "f2" and r["seed"] == "17":
                n1_best[r["asset"]] = int(r["total_disk_B"])

        assets = [a for a in by_a if a != "Avocado"]
        gains_pathA, gains_pathB, gains_bmp, gains_n1 = [], [], [], []
        for a in assets:
            d = by_a[a]
            mo_best = min(v for k, v in d.items() if k.startswith("mo_") and ("zstd" in k or "zlib6" in k))
            gains_pathA.append(100.0 * (mo_best - d.get("pathA_gate_sg16_zstd", mo_best)) / mo_best)
            gains_pathB.append(100.0 * (mo_best - d.get("pathB_raw_planes_zstd", mo_best)) / mo_best)
            bmp_v = d.get("bmp_B256_L8_zlib6", d.get("pathA_gate_sg16_zlib6", mo_best))
            gains_bmp.append(100.0 * (mo_best - bmp_v) / mo_best)
            gains_n1.append(100.0 * (mo_best - n1_best.get(a, mo_best)) / mo_best if a in n1_best else 0.0)

        x = np.arange(len(assets)); w = 0.2
        fig, ax = plt.subplots(figsize=(12.5, 4.8))
        ax.bar(x - 1.5*w, gains_pathA, w, label="Path A (gate_f + mpara + SG16 + zstd)")
        ax.bar(x - 0.5*w, gains_pathB, w, label="Path B (raw + mpara + planes + zstd)")
        ax.bar(x + 0.5*w, gains_bmp, w, label="GPU Bounded-MPara L8 + zlib6")
        ax.bar(x + 1.5*w, gains_n1, w, label="N1 Cross-MLP rANS (h32l2 fp16, paid wt)")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{a}\n({'dev' if splits[a]=='dev' else 'unseen'})" for a in assets], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Size Reduction vs Best meshopt_v1+entropy (%)")
        ax.set_title("Geometry+Index Compression Gain Relative to Strongest Tuned meshopt_v1 Baseline")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = fig_dir / "fig2_per_asset_gains.png"
        fig.savefig(p); plt.close(fig); created.append(p.name)

    # 3. Fig 3: Full-Asset Byte Accounting (Position+Index vs Geometry vs Full Asset w/ Textures)
    if full_a:
        fig, ax = plt.subplots(figsize=(11.5, 4.5))
        names = [r["asset"] for r in full_a if float(r["textures_B"]) > 0 or r["split"] == "dev"]
        rows_f = [r for r in full_a if r["asset"] in names]
        x = np.arange(len(rows_f)); w = 0.25
        ax.bar(x - w, [float(r["pos_idx_save_pct"]) for r in rows_f], w, label="Pos+Index Only Save (%)")
        ax.bar(x, [float(r["geom_save_pct"]) for r in rows_f], w, label="All Mesh Geometry+Attrs Save (%)")
        ax.bar(x + w, [float(r["full_asset_save_pct"]) for r in rows_f], w, label="Full Static Asset (incl. Textures) Save (%)")
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_xticks(x); ax.set_xticklabels([r["asset"] for r in rows_f], rotation=20, ha="right")
        ax.set_ylabel("Reduction Over meshopt_v1+zstd (%)")
        ax.set_title("N4 Full-Asset Accounting: Geometric Savings Diluted by Attributes & Textures")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = fig_dir / "fig3_full_asset_dilution.png"
        fig.savefig(p); plt.close(fig); created.append(p.name)

    # 4. Fig 4: Bounded-Depth L_max Tradeoff & Random-Access Read Amplification
    if dep and ra:
        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for asset in ("rock", "Corset", "DamagedHelmet", "DragonAttenuation"):
            sub = [r for r in dep if r["asset"] == asset and r["page_size"] == "256" and r["mode"].startswith("bounded_L")]
            sub.sort(key=lambda r: int(r["max_depth_limit"]))
            if sub:
                ax[0].plot([int(r["max_depth_limit"]) for r in sub], [float(r["bpv_pos"]) for r in sub], marker="o", label=asset)
        ax[0].set_xlabel("Max Intra-Page Dependency Depth (L_max)")
        ax[0].set_ylabel("Position + PageTable Cost (bytes/vert)")
        ax[0].set_title("Bounded-Depth Page Tradeoff (page_size=256)")
        ax[0].legend(fontsize=8)

        ra25 = [r for r in ra if float(r["target_frac"]) == 0.25]
        if ra25:
            xa = np.arange(len(ra25))
            ax[1].bar(xa - 0.18, [float(r["global_mpara_page_amp"]) for r in ra25], 0.35, label="Global mpara (DAG closure)")
            ax[1].bar(xa + 0.18, [float(r["bounded_mpara_page_amp"]) for r in ra25], 0.35, label="Bounded mpara L_max (Zero cross-page)")
            ax[1].set_xticks(xa); ax[1].set_xticklabels([r["asset"] for r in ra25], rotation=20, ha="right", fontsize=8)
            ax[1].set_ylabel("Page Read Amplification Ratio (25% random sample)")
            ax[1].set_title("Random-Access Page Closure Amplification")
            ax[1].legend(fontsize=8)
        fig.tight_layout()
        p = fig_dir / "fig4_bounded_depth_and_read_amp.png"
        fig.savefig(p); plt.close(fig); created.append(p.name)

    # 5. Fig 5: Track B Fidelity & Pose Error (Q12 vs Q14 vs Q16 vs Buggy F')
    if geom:
        fig, ax = plt.subplots(figsize=(11.5, 4.5))
        variants = ("q16_fixed_F", "q14_quant", "q12_quant", "q16_posed", "q12_posed", "q16_buggy_F_prime")
        labels_v = ("Q16 Fixed F", "Q14", "Q12", "Q16 Posed (Rigged)", "Q12 Posed (Rigged)", "Q16 Buggy F'")
        means = []
        for v in variants:
            vals = [max(float(r["hausdorff_rel"]), 1e-7) for r in geom if r["variant"] == v]
            means.append(np.median(vals) if vals else 1e-7)
        ax.bar(np.arange(len(variants)), means, color=["#2b8cbe", "#41b6c4", "#a1dab4", "#31a354", "#feb24c", "#e31a1c"])
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(variants))); ax.set_xticklabels(labels_v, rotation=18, ha="right")
        ax.set_ylabel("Median Hausdorff / Diagonal (log scale)")
        ax.set_title("Track B Geometric Fidelity Across Quantization, Rigging Pose & Cyclic Index Bug")
        fig.tight_layout()
        p = fig_dir / "fig5_trackb_fidelity_and_bug.png"
        fig.savefig(p); plt.close(fig); created.append(p.name)

    # 6. Fig 6: 4-Path LOD Streaming Cache Simulator (DragonAttenuation & Corset)
    if lod:
        sub = [r for r in lod if r["asset"] == "DragonAttenuation"]
        if sub:
            fig, ax = plt.subplots(figsize=(10.5, 4.3))
            paths = list(dict.fromkeys(r["path"] for r in sub))
            pols = ("no_cache", "lru", "error_priority")
            x = np.arange(len(paths)); w = 0.24
            for i, pol in enumerate(pols):
                vals = [
                    next((float(r["total_KB_streamed"]) for r in sub if r["path"] == pth and r["policy"] == pol), 0.0)
                    for pth in paths
                ]
                ax.bar(x + (i - 1) * w, vals, w, label=pol)
            ax.set_xticks(x); ax.set_xticklabels(paths, rotation=15, ha="right")
            ax.set_ylabel("Total Streamed Payload over 24 Camera Frames (KB)")
            ax.set_title("DragonAttenuation (139k V) 24-Frame Streaming Bandwidth: Cache Policies")
            ax.legend(fontsize=8)
            fig.tight_layout()
            p = fig_dir / "fig6_lod_streaming_bandwidth.png"
            fig.savefig(p); plt.close(fig); created.append(p.name)

    print(f"[Figures] Generated {len(created)} figures: {created}", flush=True)
    return created


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    generate_all_figures(Path(args.run))
