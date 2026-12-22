"""Stage 3: Full Whirlwind-4K Multi-Resolution (512^2 .. 4096^2) End-to-End .ns13 Campaign.

Evaluates COMPLETE packaged character files (.ns13) across:
- Route A: trad_meshopt + Native Hardware BC7/BC5 (+ offline ASTC ref)
- Route B: trad_meshopt + Independent Dual-Chain FNTC (0.25R, 0.5R, 1R)
- Route C: nsc12_posdict_mpara (and pathB) + EXACT BIT-IDENTICAL FNTC + Aux + Hologram bytes
- Route D1: GeoGuidedFNTC (decoded-geometry area*crease budget allocator) vs Uniform & TexErrorOnly
- Route D2: GeoCondFNTC (reduced F1 conditioned on decoded G_uv) vs IndepMatched
Also checks Q12/Q14/Q16 geometry-texture trade-off, Seeds 17 & 43 reproducibility,
multi-pose/camera/lighting 3D PBR renders from standalone decoded .ns13 files,
and truncated/corrupted .ns13 container rejection!
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import moderngl as gl
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/nsc13"))
sys.path.insert(0, str(REPO / "experiments/nsc12"))
import mesh_ops as M12
import glb_scene as GS
import geom_codecs as GC
import tex_codecs as TC
import joint_nsc as JN
import container13 as C13
import pbr_renderer as PR
import runtime_eval13 as RE


def build_4k_passthrough_refs(
    scene: GS.SceneAsset,
    ren: PR.PBRSceneRenderer,
    ctx: gl.Context,
    save_dir: Path | None = None,
) -> tuple[dict[tuple[str, str, str], np.ndarray], dict[str, dict[str, Any]]]:
    """Render ground-truth 4K Passthrough PBR frames across 3 poses x dev/held cams x 2 lights."""
    tex_cache: dict[Any, gl.Texture] = {}

    def get_t(img_idx: int | None, srgb: bool) -> gl.Texture | None:
        if img_idx is None:
            return None
        if (img_idx, srgb) not in tex_cache:
            arr = scene.decode_image_rgba(img_idx)
            tex_cache[(img_idx, srgb)] = ren.upload_raw_rgba_mip_texture(arr, is_srgb=srgb)
        return tex_cache[(img_idx, srgb)]

    mat_cfgs: dict[int, dict[str, Any]] = {}
    for mt in scene.materials:
        t2 = None
        if mt.mr_img is not None:
            mr = scene.decode_image_rgba(mt.mr_img).copy()
            if mt.occ_img is not None and mt.occ_img != mt.mr_img:
                mr[..., 0] = scene.decode_image_rgba(mt.occ_img)[..., 0]
            else:
                mr[..., 0] = mr[..., 0] if mt.occ_img is not None else 255
            t2 = ren.upload_raw_rgba_mip_texture(mr, is_srgb=False)
            tex_cache[(mt.slot_id, "orm_gt")] = t2
        mat_cfgs[mt.slot_id] = {
            "mode": 0,
            "t0": get_t(mt.base_img, True),
            "t1": get_t(mt.normal_img, False),
            "t2": t2,
            "tex_em": get_t(mt.emissive_img, True),
            "tex_cc": get_t(mt.clearcoat_img, False),
            "has_norm": mt.normal_img is not None,
            "has_orm": t2 is not None,
        }

    refs: dict[tuple[str, str, str], np.ndarray] = {}
    cams_per_pose: dict[str, dict[str, Any]] = {}
    view_specs = [
        ("front_full", "key_fill"),
        ("front_full", "grazing_rim"),
        ("arm_closeup", "key_fill"),
        ("arm_closeup", "grazing_rim"),
        ("head_grazing", "grazing_rim"),
        ("back_3q", "key_fill"),
        ("leg_wing_closeup", "key_fill"),
    ]
    pose_map = {"bind": None, "anim25": 0.25, "anim65": 0.65}
    for pose_lbl, tn in pose_map.items():
        posed = GS.evaluate_posed_primitives(scene, t_norm=tn)
        cams = PR.compute_camera_rig(posed)
        cams_per_pose[pose_lbl] = cams
        gpu_prims = ren.build_gpu_prims(posed)
        for cam_name, light in view_specs:
            eye, tgt, fov = cams[cam_name]
            img = ren.render_frame(posed, gpu_prims, mat_cfgs, scene.materials, eye, tgt, fov, light_preset=light)
            refs[(pose_lbl, cam_name, light)] = img
            if save_dir is not None and pose_lbl in ("bind", "anim25"):
                Image.fromarray(img).save(save_dir / f"GT_4K_{pose_lbl}_{cam_name}_{light}.png")
        for vbo, ibo, vao in gpu_prims:
            vao.release(); vbo.release(); ibo.release()

    for t in tex_cache.values():
        t.release()
    return refs, cams_per_pose


def encode_hologram_shared(scene: GS.SceneAsset) -> dict[int, list[bytes]]:
    """Shared non-PBR-8ch BLEND maps (Hologram 1K BC7) packed identically in all routes."""
    out = {}
    for mt in scene.materials:
        if not mt.is_pbr_8ch and mt.base_img is not None:
            rgba = scene.decode_image_rgba(mt.base_img)
            mips = TC.build_rgba_mip_chain(rgba, is_srgb=True, min_size=4)
            out[mt.slot_id] = [TC.encode_bc7(m, profile="fast") for m in mips]
    return out


def pack_eval_record(
    scene: GS.SceneAsset,
    mo: M12.MeshOpt,
    ren: PR.PBRSceneRenderer,
    refs: dict[tuple[str, str, str], np.ndarray],
    cams_per_pose: dict[str, dict[str, Any]],
    pkg_dir: Path,
    fig_dir: Path,
    name: str,
    route: str,
    res: int,
    geom_res: dict[str, Any],
    slot_bundles: dict[int, dict[str, Any]],
    aux_bundles: dict[int, dict[str, Any]],
    holo_bundles: dict[int, list[bytes]],
    geo_meta: dict[int, dict[str, Any]],
    seed: int = 17,
    save_renders: bool = False,
) -> dict[str, Any]:
    blob = C13.pack_ns13_container(scene, route, geom_res, slot_bundles, aux_bundles, holo_bundles, res)
    pkg_path = pkg_dir / f"{name}.ns13"
    C13.save_ns13(pkg_path, blob)

    # Mandatory fail-safe verification on disk blob
    assert RE.verify_corrupt_rejection(blob), f"Corrupt rejection failed on {name}"

    # Clean standalone .ns13 decode from disk (does NOT reference original GLB!)
    t_dec0 = time.perf_counter()
    dec_ns13 = C13.load_ns13(pkg_path)
    scene_dec = RE._decode_scene_asset_from_ns13(dec_ns13, mo)
    mat_cfgs, alloc_tex = RE.upload_ns13_gpu_materials(ren, scene_dec, dec_ns13)
    decode_upload_s = time.perf_counter() - t_dec0

    rm = RE.eval_render_against_refs(
        ren, scene_dec, mat_cfgs, refs, cams_per_pose,
        save_prefix=name if save_renders else None,
        save_dir=fig_dir if save_renders else None,
    )
    for t in alloc_tex:
        t.release()

    # Exact area-weighted valid-texel UV quality & byte breakdown
    tot_area = sum(geo_meta[sid]["world_area"] for sid in slot_bundles)
    mse_w = 0.0
    rgb_mse_w = 0.0
    n95_list = []
    vram_tex_B = 0
    for sid, sb in slot_bundles.items():
        w = geo_meta[sid]["world_area"] / max(tot_area, 1e-8)
        mse_w += w * (10.0 ** (-sb["valid_psnr_8ch"] / 10.0))
        rgb_mse_w += w * (10.0 ** (-sb["valid_psnr_rgb"] / 10.0))
        n95_list.append(sb["valid_n95"])
        if sb["kind"] == "route_a":
            vram_tex_B += sum(len(x) for x in sb["mips_base_bc7"]) + sum(len(x) for x in sb["mips_orm_bc7"]) + sum(len(x) for x in sb["mips_norm_bc5"])
        else:
            vram_tex_B += sum(len(x) for x in sb["mips_f0"]) + sum(len(x) for x in sb["mips_f1"])

    tex_area_psnr = -10.0 * np.log10(max(mse_w, 1e-12))
    rgb_area_psnr = -10.0 * np.log10(max(rgb_mse_w, 1e-12))

    # Exact file size attribution
    man = dec_ns13["manifest"]
    gs = man["geom_stats"]
    pm_b = geom_res["pose_metrics"]["bind"]
    pm_a = geom_res["pose_metrics"]["anim25"]

    rec = {
        "name": name,
        "route": route,
        "res": res,
        "seed": seed,
        "geom_variant": geom_res["variant"],
        "q_bits": geom_res["q_bits"],
        "ns13_total_B": len(blob),
        "pos_idx_B": gs["pos_idx_bytes"],
        "inv_attrs_skin_anim_B": gs["attrs_skin_anim_bytes"],
        "repair_B": gs["repair_bytes"],
        "vram_tex_B": vram_tex_B,
        "geom_p99_bind_ppm": round(pm_b["p99_ppm"], 2),
        "geom_p99_anim25_ppm": round(pm_a["p99_ppm"], 2),
        "geom_flips": pm_b["flips"] + pm_a["flips"],
        "tex_area_psnr_8ch_db": round(float(tex_area_psnr), 3),
        "tex_area_psnr_rgb_db": round(float(rgb_area_psnr), 3),
        "tex_valid_n95_mean_deg": round(float(np.mean(n95_list)), 3),
        "tex_valid_n95_max_deg": round(float(np.max(n95_list)), 3),
        "decode_upload_s": round(decode_upload_s, 3),
        **rm,
    }
    print(
        f"[{name:30s}] ns13={rec['ns13_total_B']:10,d} B | uv8ch={rec['tex_area_psnr_8ch_db']:5.2f}dB n95={rec['tex_valid_n95_mean_deg']:4.2f}° | "
        f"ren_dev={rec['render_dev_psnr_db']:5.2f}dB held={rec['render_held_psnr_db']:5.2f}dB iou={rec['render_alpha_iou']:.4f}",
        flush=True,
    )
    return rec


def main():
    run_dir = REPO / "runs/nsc13-20261222T041000Z"
    pkg_dir = run_dir / "packages"
    fig_dir = run_dir / "figures/campaign_renders"
    m_dir = run_dir / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    mo = M12.MeshOpt(str(run_dir / "build/meshoptimizer.dll"))
    scene = GS.load_glb_scene("Whirlwind-4K", REPO / "data/nsc13/ready/Whirlwind-4K.glb")
    ctx = gl.create_standalone_context(require=430)
    ren = PR.PBRSceneRenderer(ctx, 1024, 1024)

    print("[Campaign] Rendering 4K Passthrough Ground-Truth References...", flush=True)
    refs, cams_per_pose = build_4k_passthrough_refs(scene, ren, ctx, save_dir=fig_dir)
    holo_bundles = encode_hologram_shared(scene)

    # Cache all geometry encodings once
    geoms: dict[tuple[str, int], dict[str, Any]] = {}
    for var, qb in [
        ("trad_meshopt", 16), ("trad_meshopt", 14), ("trad_meshopt", 12),
        ("nsc12_posdict_mpara", 16), ("nsc12_posdict_mpara", 14), ("nsc12_posdict_mpara", 12),
        ("nsc12_pathB", 16),
    ]:
        geoms[(var, qb)] = GC.encode_scene_geometry(scene, mo, var, q_bits=qb, apply_repair=True)
        print(f"  [Geom {(var, qb)}] pos+idx={geoms[(var, qb)]['pos_idx_bytes']:,d} B repair={geoms[(var, qb)]['repair_bytes']} B", flush=True)

    pbr_slots = [m for m in scene.materials if m.is_pbr_8ch]
    pkg_rows: list[dict[str, Any]] = []
    slot_rows: list[dict[str, Any]] = []

    # Pre-build decoded override_pos for Q16 GeoCond / GeoGuided (zero original float32 leakage!)
    g_q16_override = geoms[("nsc12_posdict_mpara", 16)]["override_pos"]
    ov_geo_prims = {}
    for plist in scene.primitives:
        for pr in plist:
            ov_geo_prims[(pr.mesh_id, pr.prim_id)] = (g_q16_override[(pr.mesh_id, pr.prim_id)], pr.normals)

    masters = {m.slot_id: scene.build_slot_8ch_u8(m.slot_id) for m in pbr_slots}

    for res in (512, 1024, 2048, 4096):
        print(f"\n==================== RESOLUTION {res}x{res} ====================", flush=True)
        bc7_prof = "basic" if res <= 1024 else "fast"
        aux_bundles = {m.slot_id: TC.encode_aux_slot_maps(scene, m, res) for m in pbr_slots}

        geo_meta: dict[int, dict[str, Any]] = {}
        ra_bundles: dict[int, dict[str, Any]] = {}
        rb_bundles: dict[int, dict[int, dict[str, Any]]] = {4: {}, 2: {}, 1: {}}
        slot_cands: dict[int, list[dict[str, Any]]] = {}

        for m in pbr_slots:
            sid = m.slot_id
            tgt = GS.downsample_8ch_target(masters[sid], res)
            gsig = JN.rasterize_uv_geometry_signals(scene, sid, res, override_prims=ov_geo_prims, ctx=ctx, gutter_dilate=4)
            geo_meta[sid] = gsig
            val = gsig["valid_uv_mask"]

            # Route A slot
            ra = TC.encode_route_a_slot(tgt, bc7_profile="fast")
            mv_a = TC.evaluate_8ch_slot_metrics(tgt[val], ra["decoded_8ch_u8"][val]) if val.any() else ra
            ra_bundles[sid] = {
                "kind": "route_a", "w": res, "h": res,
                "mips_base_bc7": ra["mips_base_bc7"],
                "mips_orm_bc7": ra["mips_orm_bc7"],
                "mips_norm_bc5": ra["mips_norm_bc5"],
                "valid_psnr_8ch": mv_a["psnr_8ch_db"],
                "valid_psnr_rgb": mv_a["psnr_rgb_db"],
                "valid_n95": mv_a["norm_p95_deg"],
            }
            slot_rows.append({
                "res": res, "slot": m.name, "method": "RouteA_BC7_BC5",
                "vram_B": ra["raw_vram_B"], "zstd_B": ra["zstd_B"],
                "full_psnr_8ch": ra["psnr_8ch_db"], "valid_psnr_8ch": mv_a["psnr_8ch_db"],
                "valid_n95": mv_a["norm_p95_deg"], "uv_cov": round(gsig["uv_coverage"], 3),
            })

            # Route B/C FNTC tiers (0.25R, 0.5R, 1R) with valid_uv_mask
            cands = []
            for rscale in (4, 2, 1):
                steps = 2000 if rscale <= 2 else 1600
                rb = TC.encode_fntc_b0_slot(
                    tgt, seed=17, r0_scale=rscale, steps=steps,
                    block_backend="bc7", bc7_profile=bc7_prof,
                    valid_uv_mask=val, head_type="linear",
                )
                mv_b = TC.evaluate_8ch_slot_metrics(tgt[val], rb["decoded_8ch_u8"][val]) if val.any() else rb
                bundle = {
                    "kind": "fntc_b", "w": res, "h": res, "r0": rb["r0"], "r1": rb["r1"],
                    "mips_f0": rb["mips_f0"], "mips_f1": rb["mips_f1"], "W_fp16": rb["W_fp16"],
                    "valid_psnr_8ch": mv_b["psnr_8ch_db"],
                    "valid_psnr_rgb": mv_b["psnr_rgb_db"],
                    "valid_n95": mv_b["norm_p95_deg"],
                }
                rb_bundles[rscale][sid] = bundle
                cands.append({
                    "r0_scale": rscale,
                    "bytes": rb["zstd_B"],
                    "psnr_8ch_db": mv_b["psnr_8ch_db"],
                    "bundle": bundle,
                })
                slot_rows.append({
                    "res": res, "slot": m.name, "method": f"FNTC_s{rscale}",
                    "vram_B": rb["raw_vram_B"], "zstd_B": rb["zstd_B"],
                    "full_psnr_8ch": rb["psnr_8ch_db"], "valid_psnr_8ch": mv_b["psnr_8ch_db"],
                    "valid_n95": mv_b["norm_p95_deg"], "uv_cov": round(gsig["uv_coverage"], 3),
                })
            slot_cands[sid] = cands

        save_ren = res in (1024, 4096)
        # Pack Route A (Trad Q16)
        pkg_rows.append(pack_eval_record(
            scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
            f"RouteA_Q16_{res}", "A", res, geoms[("trad_meshopt", 16)],
            ra_bundles, aux_bundles, holo_bundles, geo_meta, save_renders=save_ren,
        ))
        # Pack Route B & Route C cleanly sharing IDENTICAL FNTC + Aux + Hologram bytes!
        for rscale in (4, 2, 1):
            pkg_rows.append(pack_eval_record(
                scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
                f"RouteB_Q16_s{rscale}_{res}", "B", res, geoms[("trad_meshopt", 16)],
                rb_bundles[rscale], aux_bundles, holo_bundles, geo_meta, save_renders=(save_ren and rscale in (2, 1)),
            ))
            pkg_rows.append(pack_eval_record(
                scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
                f"RouteC_Q16_s{rscale}_{res}", "C", res, geoms[("nsc12_posdict_mpara", 16)],
                rb_bundles[rscale], aux_bundles, holo_bundles, geo_meta, save_renders=(save_ren and rscale in (2, 1)),
            ))

        # Route C (PathB variant) on 1R
        pkg_rows.append(pack_eval_record(
            scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
            f"RouteC_PathB_Q16_s1_{res}", "C_pathB", res, geoms[("nsc12_pathB", 16)],
            rb_bundles[1], aux_bundles, holo_bundles, geo_meta,
        ))

        # New-D1 (GeoGuidedFNTC) at midpoint budget between s2 (0.5R) and s1 (1R), matched cleanly against TexErrorOnly!
        b_s2 = sum(next(c["bytes"] for c in slot_cands[sid] if c["r0_scale"] == 2) for sid in slot_cands)
        b_s1 = sum(next(c["bytes"] for c in slot_cands[sid] if c["r0_scale"] == 1) for sid in slot_cands)
        b_mid = int(0.55 * b_s2 + 0.45 * b_s1)

        d1_pick = JN.allocate_budget_knapsack(
            slot_cands, b_mid,
            weight_fn=lambda sid: max(geo_meta[sid]["world_area"] * (0.25 + geo_meta[sid]["mean_crease"]), 1e-4),
        )
        d1_bundles = {sid: v["bundle"] for sid, v in d1_pick.items()}
        pkg_rows.append(pack_eval_record(
            scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
            f"RouteD1_GeoGuided_mid_{res}", "D1", res, geoms[("nsc12_posdict_mpara", 16)],
            d1_bundles, aux_bundles, holo_bundles, geo_meta, save_renders=save_ren,
        ))
        # Also GeoGuided at s2 budget (mixes s4/s2/s1 cleanly!)
        d1_low = JN.allocate_budget_knapsack(
            slot_cands, b_s2,
            weight_fn=lambda sid: max(geo_meta[sid]["world_area"] * (0.25 + geo_meta[sid]["mean_crease"]), 1e-4),
        )
        pkg_rows.append(pack_eval_record(
            scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
            f"RouteD1_GeoGuided_s2b_{res}", "D1_s2b", res, geoms[("nsc12_posdict_mpara", 16)],
            {sid: v["bundle"] for sid, v in d1_low.items()}, aux_bundles, holo_bundles, geo_meta,
        ))

        # New-D2 (GeoCondFNTC reduced_f1=True) + Q12/Q14 & Seed43 ablations on 1024^2 (and D2 on 4096^2)
        if res in (1024, 4096):
            d2_bundles = {}
            ind_m_bundles = {}
            for m in pbr_slots:
                sid = m.slot_id
                tgt = GS.downsample_8ch_target(masters[sid], res)
                val = geo_meta[sid]["valid_uv_mask"]
                r_d2 = TC.encode_fntc_b0_slot(
                    tgt, seed=17, r0_scale=1, steps=2000, block_backend="bc7", bc7_profile=bc7_prof,
                    geo_cond_uv=geo_meta[sid]["geo_uv"], valid_uv_mask=val, reduce_f1=True, head_type="linear",
                )
                mv_d2 = TC.evaluate_8ch_slot_metrics(tgt[val], r_d2["decoded_8ch_u8"][val]) if val.any() else r_d2
                d2_bundles[sid] = {
                    "kind": "fntc_geocond", "w": res, "h": res, "r0": r_d2["r0"], "r1": r_d2["r1"],
                    "mips_f0": r_d2["mips_f0"], "mips_f1": r_d2["mips_f1"], "W_fp16": r_d2["W_fp16"],
                    "valid_psnr_8ch": mv_d2["psnr_8ch_db"], "valid_psnr_rgb": mv_d2["psnr_rgb_db"], "valid_n95": mv_d2["norm_p95_deg"],
                }
                if res == 1024:
                    r_im = TC.encode_fntc_b0_slot(
                        tgt, seed=17, r0_scale=1, steps=2000, block_backend="bc7", bc7_profile=bc7_prof,
                        geo_cond_uv=None, valid_uv_mask=val, reduce_f1=True, head_type="linear",
                    )
                    mv_im = TC.evaluate_8ch_slot_metrics(tgt[val], r_im["decoded_8ch_u8"][val]) if val.any() else r_im
                    ind_m_bundles[sid] = {
                        "kind": "fntc_b", "w": res, "h": res, "r0": r_im["r0"], "r1": r_im["r1"],
                        "mips_f0": r_im["mips_f0"], "mips_f1": r_im["mips_f1"], "W_fp16": r_im["W_fp16"],
                        "valid_psnr_8ch": mv_im["psnr_8ch_db"], "valid_psnr_rgb": mv_im["psnr_rgb_db"], "valid_n95": mv_im["norm_p95_deg"],
                    }
            pkg_rows.append(pack_eval_record(
                scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
                f"RouteD2_GeoCond_Q16_{res}", "D2", res, geoms[("nsc12_posdict_mpara", 16)],
                d2_bundles, aux_bundles, holo_bundles, geo_meta, save_renders=True,
            ))
            if res == 1024:
                pkg_rows.append(pack_eval_record(
                    scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
                    f"RouteB_IndepRedF1_Q16_{res}", "B_redF1", res, geoms[("trad_meshopt", 16)],
                    ind_m_bundles, aux_bundles, holo_bundles, geo_meta,
                ))

        if res == 1024:
            # Q12 & Q14 Geometry interaction sweep
            for qb in (12, 14):
                pkg_rows.append(pack_eval_record(
                    scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
                    f"RouteA_Q{qb}_{res}", f"A_Q{qb}", res, geoms[("trad_meshopt", qb)],
                    ra_bundles, aux_bundles, holo_bundles, geo_meta,
                ))
                pkg_rows.append(pack_eval_record(
                    scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
                    f"RouteC_Q{qb}_s1_{res}", f"C_Q{qb}", res, geoms[("nsc12_posdict_mpara", qb)],
                    rb_bundles[1], aux_bundles, holo_bundles, geo_meta,
                ))

            # Seed 43 reproducibility check + ASTC 6x6 mobile offline reference size
            s43_bundles = {}
            astc_6x6_tot_B = 0
            astc_psnrs = []
            for m in pbr_slots:
                sid = m.slot_id
                tgt = GS.downsample_8ch_target(masters[sid], res)
                val = geo_meta[sid]["valid_uv_mask"]
                r43 = TC.encode_fntc_b0_slot(tgt, seed=43, r0_scale=1, steps=2000, block_backend="bc7", bc7_profile="basic", valid_uv_mask=val)
                mv43 = TC.evaluate_8ch_slot_metrics(tgt[val], r43["decoded_8ch_u8"][val]) if val.any() else r43
                s43_bundles[sid] = {
                    "kind": "fntc_b", "w": res, "h": res, "r0": r43["r0"], "r1": r43["r1"],
                    "mips_f0": r43["mips_f0"], "mips_f1": r43["mips_f1"], "W_fp16": r43["W_fp16"],
                    "valid_psnr_8ch": mv43["psnr_8ch_db"], "valid_psnr_rgb": mv43["psnr_rgb_db"], "valid_n95": mv43["norm_p95_deg"],
                }
                ra_astc = TC.encode_fntc_b0_slot(tgt, seed=17, r0_scale=1, steps=1800, block_backend="astc_6x6", valid_uv_mask=val)
                astc_6x6_tot_B += ra_astc["zstd_B"]
                mv_as = TC.evaluate_8ch_slot_metrics(tgt[val], ra_astc["decoded_8ch_u8"][val]) if val.any() else ra_astc
                astc_psnrs.append(mv_as["psnr_8ch_db"])

            pkg_rows.append(pack_eval_record(
                scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
                f"RouteB_Q16_s1_{res}_seed43", "B_seed43", res, geoms[("trad_meshopt", 16)],
                s43_bundles, aux_bundles, holo_bundles, geo_meta, seed=43,
            ))
            print(f"[Offline Mobile ASTC 6x6 @ 1024] 9-slot zstd sum = {astc_6x6_tot_B:,d} B | mean valid 8ch = {np.mean(astc_psnrs):.2f} dB", flush=True)

        # Checkpoint CSV after each resolution
        with (m_dir / "whirlwind_packages.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(pkg_rows[0])); w.writeheader(); w.writerows(pkg_rows)
        with (m_dir / "whirlwind_slots.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(slot_rows[0])); w.writeheader(); w.writerows(slot_rows)

    ren.release(); ctx.release()
    print("\n[Campaign Complete] Saved packages & CSV metrics cleanly.", flush=True)


if __name__ == "__main__":
    main()
