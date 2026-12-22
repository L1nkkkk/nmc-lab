"""Apples-to-apples evaluation of NSC 13 routes (RouteA_BC7, RouteB_FNTC_s1, RouteB_FNTC_s2,
RouteC_FNTC_s1) AND Neural Geo + Identical FNTC directly inside NSC 14's exact 3840x2160
render14 + evaluate14 pipeline.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "nsc13"))

import container13 as C13
import runtime_eval13 as RE13
import evaluate14
import mesh14
import render14
import codec14
import explore14


def eval_ns13_on_nsc14(glb_path: Path, ns13_paths: list[Path], neural_arch: Path | None,
                       mo_path: Path, out_dir: Path, samples: int = 100000, w: int = 3840, h: int = 2160):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gallery").mkdir(exist_ok=True)

    # Note: render14's nsc13 pbr_renderer works cleanly with RE13
    mo = mesh14.MeshOpt(mo_path)
    sc_ref = mesh14.GS.load_glb_scene(glb_path.stem, glb_path)
    poses = [0.25, 0.65] if glb_path.stem != "Whirlwind-4K" else [0.25, 0.65, 0.85]
    posed_refs = {t: mesh14.GS.evaluate_posed_primitives(sc_ref, t) for t in poses}
    scale = max(float(np.linalg.norm(np.ptp(np.vstack([x["pos"] for x in posed_refs[0.25]]), axis=0))), 1e-8)

    ren = render14.renderer(w, h)
    posed0 = posed_refs[0.25]
    cams = render14.cameras(glb_path.stem, posed0)
    views_list = ["front_full", "hide", "horn", "fang"] if glb_path.stem == "Beast" else ["front_full", "joint", "macro", "plate"]
    cfg_ref, _tref = render14.upload(ren, sc_ref)
    ref_renders = {}
    for vn in views_list:
        for ch in ("pbr", "clay", "color"):
            ref_renders[(vn, ch)] = render14.frame(ren, posed0, cfg_ref, sc_ref.materials, cams[vn], "key_fill", ch)

    surf_rows = []
    view_rows = []
    summary_rows = []

    mo13 = RE13.GC.M12.MeshOpt(mo_path)

    for ns13_p in ns13_paths:
        t0 = time.perf_counter()
        dec_ns13 = C13.load_ns13(ns13_p)
        sc_dec = RE13._decode_scene_asset_from_ns13(dec_ns13, mo13)
        t_geo_ms = (time.perf_counter() - t0) * 1000.0
        cfg_dec, _tdec = RE13.upload_ns13_gpu_materials(ren, sc_dec, dec_ns13)

        worst_p99 = 0.0
        worst_ang = 0.0
        for pose in poses:
            posed_rec = mesh14.GS.evaluate_posed_primitives(sc_dec, pose)
            va, fa = evaluate14.triangles(posed_refs[pose])
            vb, fb = evaluate14.triangles(posed_rec)
            m1 = evaluate14.directional((va, fa), (vb, fb), samples, scale, 17)
            m2 = evaluate14.directional((vb, fb), (va, fa), samples, scale, 17)
            worst_p99 = max(worst_p99, m1["p99_ppm"], m2["p99_ppm"])
            worst_ang = max(worst_ang, m1["angle_mean"], m2["angle_mean"])
            surf_rows.append({
                "mode": ns13_p.stem, "stream_bytes": dec_ns13["total_bytes"], "pose": pose,
                "ref_to_rec_p99_ppm": m1["p99_ppm"], "rec_to_ref_p99_ppm": m2["p99_ppm"],
                "ref_to_rec_angle_mean": m1["angle_mean"], "rec_to_ref_angle_mean": m2["angle_mean"],
                "geo_dec_ms": round(t_geo_ms, 2),
            })

        posed_dec0 = mesh14.GS.evaluate_posed_primitives(sc_dec, 0.25)
        min_pbr_roi = 999.0
        for vn in views_list:
            x0, y0, x1, y1 = render14.crop_box(ref_renders[(vn, "pbr")])
            for ch in ("pbr", "clay", "color"):
                rec_img = render14.frame(ren, posed_dec0, cfg_dec, sc_dec.materials, cams[vn], "key_fill", ch)
                ref_img = ref_renders[(vn, ch)]
                m = render14.metrics(ref_img, rec_img)
                m_roi = render14.metrics(ref_img[y0:y1, x0:x1], rec_img[y0:y1, x0:x1])
                if ch == "pbr":
                    min_pbr_roi = min(min_pbr_roi, m_roi["psnr_db"])
                    render14.save(out_dir / "gallery" / f"{vn}-pbr-{ns13_p.stem}-roi.png", rec_img[y0:y1, x0:x1])
                view_rows.append({
                    "mode": ns13_p.stem, "view": vn, "channel": ch,
                    "psnr_db": m["psnr_db"], "edge_corr": m["edge_corr"],
                    "roi_psnr_db": m_roi["psnr_db"], "roi_sharp_ratio": m_roi["sharp_ratio"], "roi_edge_corr": m_roi["edge_corr"],
                })
        for t in _tdec:
            t.release()
        summary_rows.append({
            "mode": ns13_p.stem, "stream_bytes": dec_ns13["total_bytes"],
            "worst_p99_ppm": round(worst_p99, 2), "worst_angle_deg": round(worst_ang, 3),
            "min_pbr_roi_db": round(min_pbr_roi, 3), "geo_dec_ms": round(t_geo_ms, 2),
        })
        print(f"NSC13 {ns13_p.stem:28s} | bytes={dec_ns13['total_bytes']:10,d} | p99={worst_p99:7.1f} ppm | min_pbr_roi={min_pbr_roi:.2f} dB")

    # Combo: Neural Geometry (.e14/.n14) + Identical FNTC material from last RouteB_s1 package
    if neural_arch is not None and ns13_paths:
        fntc_ref_ns13 = next((p for p in ns13_paths if "RouteB_s1" in p.stem or "RouteB_Q16_s1" in p.stem), ns13_paths[0])
        dec_fntc = C13.load_ns13(fntc_ref_ns13)
        if neural_arch.suffix == ".e14":
            sc_n, _, _, _, n_geo_ms, *_ = explore14.decode_e14_archive(neural_arch, mo, "cuda", level=2, textures=False)
        else:
            sc_n, _, _, _, _ = codec14.decode(neural_arch, mo, "cuda", level=2, textures=False)
            n_geo_ms = 0.0
        # Upload identical FNTC GPU materials onto the neural geometry scene!
        cfg_combo, _tcombo = RE13.upload_ns13_gpu_materials(ren, sc_n, dec_fntc)
        posed_n0 = mesh14.GS.evaluate_posed_primitives(sc_n, 0.25)

        worst_p99 = 0.0
        worst_ang = 0.0
        for pose in poses:
            pr = mesh14.GS.evaluate_posed_primitives(sc_n, pose)
            va, fa = evaluate14.triangles(posed_refs[pose])
            vb, fb = evaluate14.triangles(pr)
            m1 = evaluate14.directional((va, fa), (vb, fb), samples, scale, 17)
            m2 = evaluate14.directional((vb, fb), (va, fa), samples, scale, 17)
            worst_p99 = max(worst_p99, m1["p99_ppm"], m2["p99_ppm"])
            worst_ang = max(worst_ang, m1["angle_mean"], m2["angle_mean"])

        min_pbr_roi = 999.0
        for vn in views_list:
            x0, y0, x1, y1 = render14.crop_box(ref_renders[(vn, "pbr")])
            for ch in ("pbr", "clay", "color"):
                rec_img = render14.frame(ren, posed_n0, cfg_combo, sc_n.materials, cams[vn], "key_fill", ch)
                ref_img = ref_renders[(vn, ch)]
                m = render14.metrics(ref_img, rec_img)
                m_roi = render14.metrics(ref_img[y0:y1, x0:x1], rec_img[y0:y1, x0:x1])
                if ch == "pbr":
                    min_pbr_roi = min(min_pbr_roi, m_roi["psnr_db"])
                    render14.save(out_dir / "gallery" / f"{vn}-pbr-NeuralGeo_plus_{fntc_ref_ns13.stem}-roi.png", rec_img[y0:y1, x0:x1])
                view_rows.append({
                    "mode": f"NeuralGeo+{fntc_ref_ns13.stem}", "view": vn, "channel": ch,
                    "psnr_db": m["psnr_db"], "edge_corr": m["edge_corr"],
                    "roi_psnr_db": m_roi["psnr_db"], "roi_sharp_ratio": m_roi["sharp_ratio"], "roi_edge_corr": m_roi["edge_corr"],
                })
        for t in _tcombo:
            t.release()
        summary_rows.append({
            "mode": f"NeuralGeo+{fntc_ref_ns13.stem}", "stream_bytes": -1,
            "worst_p99_ppm": round(worst_p99, 2), "worst_angle_deg": round(worst_ang, 3),
            "min_pbr_roi_db": round(min_pbr_roi, 3), "geo_dec_ms": round(n_geo_ms, 2),
        })
        print(f"COMBO NeuralGeo+{fntc_ref_ns13.stem} | p99={worst_p99:7.1f} ppm | min_pbr_roi={min_pbr_roi:.2f} dB")

    pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(surf_rows).to_csv(out_dir / "surface.csv", index=False)
    pd.DataFrame(view_rows).to_csv(out_dir / "views.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--glb", required=True)
    p.add_argument("--ns13", nargs="+", required=True)
    p.add_argument("--neural-arch", default=None)
    p.add_argument("--lib", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=100000)
    p.add_argument("--w", type=int, default=3840)
    p.add_argument("--h", type=int, default=2160)
    args = p.parse_args()
    eval_ns13_on_nsc14(
        Path(args.glb),
        [Path(x) for x in args.ns13],
        Path(args.neural_arch) if args.neural_arch else None,
        Path(args.lib),
        Path(args.out),
        samples=args.samples, w=args.w, h=args.h,
    )


if __name__ == "__main__":
    main()
