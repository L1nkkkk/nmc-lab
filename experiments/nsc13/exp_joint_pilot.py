"""Stage 2 Pilot: Test New-D1 (GeoGuidedFNTC) & New-D2 (GeoCondFNTC + all 4 mandatory controls) on Whirlwind-4K."""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import moderngl as gl
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/nsc13"))
import glb_scene as GS
import tex_codecs as TC
import joint_nsc as JN


def main():
    run_dir = REPO / "runs/nsc13-20261222T041000Z"
    sc = GS.load_glb_scene("Whirlwind-4K", REPO / "data/nsc13/ready/Whirlwind-4K.glb")
    ctx = gl.create_standalone_context()
    rows_d2 = []
    rows_d1 = []

    try:
        # ------------------------------------------------------------------
        # Part A: New-D2 (GeoCondFNTC) + all 4 mandatory controls on 3 pilot slots @ 1024^2
        # ------------------------------------------------------------------
        pilot_slots = [(7, "M_Robot_Arms"), (1, "M_Robot_Head"), (5, "M_Robot_Wings_1")]
        res = 1024
        for sid, sname in pilot_slots:
            master = sc.build_slot_8ch_u8(sid)
            tgt = GS.downsample_8ch_target(master, res)
            gsig = JN.rasterize_uv_geometry_signals(sc, sid, res, ctx=ctx, gutter_dilate=4)
            geo = gsig["geo_uv"]
            val = gsig["valid_uv_mask"]

            # 1) LinearGeo control
            lg = JN.eval_linear_geo_baseline(geo, tgt, val)
            lg_val = TC.evaluate_8ch_slot_metrics(tgt[val], lg["decoded_8ch_u8"][val]) if val.any() else lg
            rows_d2.append({
                "slot": sname, "variant": "LinearGeo", "bytes": 40,
                "psnr_8ch": lg["psnr_8ch_db"], "psnr_valid": lg_val["psnr_8ch_db"],
                "n95": lg["norm_p95_deg"], "n95_valid": lg_val["norm_p95_deg"],
                "uv_cov": round(gsig["uv_coverage"], 3),
            })

            # Compare both affine linear head and tiny mlp16 head (nonlinear G_uv interaction!)
            for htype in ("linear", "mlp16"):
                # IndepMatched baseline: pure FNTC (no geo), reduced_f1=True vs r0_scale=1 reduced_f1=True (same bytes!)
                # Wait: IndepMatched equal-byte baseline matches GeoCond's texture+head size (r0=1, reduce_f1=True -> same bytes!)
                configs = [
                    ("IndepMatched", None, True),
                    ("GeoCond", geo, True),
                    ("ZeroGeo", np.zeros_like(geo), True),
                    ("ShuffledGeo", JN.make_shuffled_geo(geo, seed=99), True),
                ]
                for cname, gmap, rf1 in configs:
                    r = TC.encode_fntc_b0_slot(
                        tgt, seed=17, r0_scale=1, steps=2000,
                        block_backend="bc7", bc7_profile="fast",
                        geo_cond_uv=gmap, valid_uv_mask=val, reduce_f1=rf1, head_type=htype,
                    )
                    m_val = TC.evaluate_8ch_slot_metrics(tgt[val], r["decoded_8ch_u8"][val]) if val.any() else r
                    rows_d2.append({
                        "slot": sname, "variant": f"{cname}_{htype}", "bytes": r["zstd_B"],
                        "psnr_8ch": r["psnr_8ch_db"], "psnr_valid": m_val["psnr_8ch_db"],
                        "n95": r["norm_p95_deg"], "n95_valid": m_val["norm_p95_deg"],
                        "uv_cov": round(gsig["uv_coverage"], 3),
                    })
                    print(f"[D2 {sname:13s}] {cname+'_'+htype:20s} zstd={r['zstd_B']:8,d} | full={r['psnr_8ch_db']:.2f}dB val={m_val['psnr_8ch_db']:.2f}dB n95_val={m_val['norm_p95_deg']:.2f}°", flush=True)

        # ------------------------------------------------------------------
        # Part B: New-D1 (GeoGuidedFNTC) across ALL 9 PBR slots of Whirlwind-4K @ 1024^2
        # Compare Uniform (0.5R) vs GeoGuided (decoded geometry area*crease) vs TexErrorOnly @ SAME budget!
        # ------------------------------------------------------------------
        pbr_slots = [m for m in sc.materials if m.is_pbr_8ch]
        slot_cands: dict[int, list[dict]] = {}
        geo_meta: dict[int, dict] = {}
        tex_var_meta: dict[int, float] = {}
        unif_budget = 0

        for m in pbr_slots:
            sid = m.slot_id
            tgt = GS.downsample_8ch_target(sc.build_slot_8ch_u8(sid), 1024)
            gsig = JN.rasterize_uv_geometry_signals(sc, sid, 1024, ctx=ctx, gutter_dilate=4)
            geo_meta[sid] = gsig
            val = gsig["valid_uv_mask"]
            # Proxy tex spatial complexity (only used by TexErrorOnly oracle baseline!)
            tf = tgt.astype(np.float32) / 255.0
            lap = np.abs(tf[1:, :-1, :3] - tf[:-1, :-1, :3]).mean() + np.abs(tf[:-1, 1:, :3] - tf[:-1, :-1, :3]).mean()
            tex_var_meta[sid] = float(lap) * float(gsig["uv_coverage"])

            cands = []
            for rscale in (4, 2, 1):
                r = TC.encode_fntc_b0_slot(
                    tgt, seed=17, r0_scale=rscale, steps=1800,
                    block_backend="bc7", bc7_profile="fast",
                    valid_uv_mask=val, head_type="linear",
                )
                m_val = TC.evaluate_8ch_slot_metrics(tgt[val], r["decoded_8ch_u8"][val]) if val.any() else r
                cands.append({
                    "r0_scale": rscale,
                    "bytes": r["zstd_B"],
                    "psnr_8ch_db": m_val["psnr_8ch_db"],
                    "psnr_full_db": r["psnr_8ch_db"],
                    "norm_p95_val": m_val["norm_p95_deg"],
                    "uv_cov": gsig["uv_coverage"],
                })
                if rscale == 2:
                    unif_budget += r["zstd_B"]
            slot_cands[sid] = cands

        # Evaluate 3 allocators at exact Uniform-0.5R byte budget
        allocs = {
            "Uniform_0.5R": {sid: next(c for c in cs if c["r0_scale"] == 2) for sid, cs in slot_cands.items()},
            "GeoGuided_D1": JN.allocate_budget_knapsack(
                slot_cands, unif_budget,
                weight_fn=lambda sid: max(geo_meta[sid]["world_area"] * (0.25 + geo_meta[sid]["mean_crease"]), 1e-4),
            ),
            "TexErrorOnly": JN.allocate_budget_knapsack(
                slot_cands, unif_budget,
                weight_fn=lambda sid: max(tex_var_meta[sid], 1e-4),
            ),
        }
        for aname, picked in allocs.items():
            tot_b = sum(v["bytes"] for v in picked.values())
            w_area = sum(geo_meta[sid]["world_area"] for sid in picked)
            # Surface-area-weighted average valid PSNR (faithful to 3D visibility!)
            avg_mse = sum(
                (geo_meta[sid]["world_area"] / max(w_area, 1e-8)) * (10.0 ** (-picked[sid]["psnr_8ch_db"] / 10.0))
                for sid in picked
            )
            mean_psnr = -10.0 * np.log10(max(avg_mse, 1e-12))
            unweighted_psnr = float(np.mean([v["psnr_8ch_db"] for v in picked.values()]))
            scales = {sc.materials[sid].name.replace("M_Robot_", ""): v["r0_scale"] for sid, v in picked.items()}
            rows_d1.append({
                "allocator": aname, "budget_B": unif_budget, "total_B": tot_b,
                "area_w_psnr_db": round(float(mean_psnr), 3),
                "slot_mean_psnr_db": round(unweighted_psnr, 3),
                "scales": str(scales),
            })
            print(f"[D1 {aname:13s}] bytes={tot_b:9,d}/{unif_budget:9,d} | area_w_psnr={mean_psnr:.3f}dB | slot_mean={unweighted_psnr:.3f}dB | {scales}", flush=True)
    finally:
        ctx.release()

    m_dir = run_dir / "metrics"
    with (m_dir / "joint_d2_controls.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows_d2[0])); w.writeheader(); w.writerows(rows_d2)
    with (m_dir / "joint_d1_alloc.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows_d1[0])); w.writeheader(); w.writerows(rows_d1)


if __name__ == "__main__":
    main()
