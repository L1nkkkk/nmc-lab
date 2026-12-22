"""Stage 5: Frozen Held-Out Rigged Asset Generalization (SWAT, WarriorGirl, FireDragon, Beast).

All hyperparameters & allocation rules frozen on Whirlwind-4K.
Explicitly validates texture deduplication on Beast (17 PBR slots sharing 1 texture triplet).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import moderngl as gl
import numpy as np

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
import run_whirlwind_campaign as WC


def eval_asset(name: str, scene: GS.SceneAsset, mo: M12.MeshOpt, ren: PR.PBRSceneRenderer, ctx: gl.Context, pkg_dir: Path, fig_dir: Path, res: int = 1024) -> list[dict[str, Any]]:
    print(f"\n==================== HELD-OUT ASSET: {name} ====================", flush=True)
    refs, cams_per_pose = WC.build_4k_passthrough_refs(scene, ren, ctx, save_dir=fig_dir if name in ("FireDragon", "Beast") else None)
    holo_bundles = WC.encode_hologram_shared(scene)

    g_trad = GC.encode_scene_geometry(scene, mo, "trad_meshopt", q_bits=16, apply_repair=True)
    g_nsc12 = GC.encode_scene_geometry(scene, mo, "nsc12_posdict_mpara", q_bits=16, apply_repair=True)

    pbr_slots = [m for m in scene.materials if m.is_pbr_8ch]
    aux_bundles = {m.slot_id: TC.encode_aux_slot_maps(scene, m, res) for m in pbr_slots}

    # Deduplicate shared texture triplets cleanly (critical for Beast 17 -> 1!)
    sig_cache: dict[tuple, dict[str, Any]] = {}
    geo_meta: dict[int, dict[str, Any]] = {}
    ra_bundles: dict[int, dict[str, Any]] = {}
    rb_bundles: dict[int, dict[int, dict[str, Any]]] = {2: {}, 1: {}}
    d2_bundles: dict[int, dict[str, Any]] = {}

    ov_q16 = {(pr.mesh_id, pr.prim_id): (g_nsc12["override_pos"][(pr.mesh_id, pr.prim_id)], pr.normals) for plist in scene.primitives for pr in plist}

    for m in pbr_slots:
        sid = m.slot_id
        gsig = JN.rasterize_uv_geometry_signals(scene, sid, res, override_prims=ov_q16, ctx=ctx, gutter_dilate=4)
        geo_meta[sid] = gsig
        val = gsig["valid_uv_mask"]
        sig_key = (m.base_img, m.normal_img, m.mr_img, m.occ_img)

        if sig_key in sig_cache:
            cached = sig_cache[sig_key]
            ra_bundles[sid] = dict(cached["ra"])
            rb_bundles[2][sid] = dict(cached["s2"])
            rb_bundles[1][sid] = dict(cached["s1"])
            d2_bundles[sid] = dict(cached["d2"])
            continue

        tgt = GS.downsample_8ch_target(scene.build_slot_8ch_u8(sid), res)
        ra = TC.encode_route_a_slot(tgt, bc7_profile="fast")
        mva = TC.evaluate_8ch_slot_metrics(tgt[val], ra["decoded_8ch_u8"][val]) if val.any() else ra
        ra_b = {
            "kind": "route_a", "w": res, "h": res, "dedup_key": sig_key,
            "mips_base_bc7": ra["mips_base_bc7"], "mips_orm_bc7": ra["mips_orm_bc7"], "mips_norm_bc5": ra["mips_norm_bc5"],
            "valid_psnr_8ch": mva["psnr_8ch_db"], "valid_psnr_rgb": mva["psnr_rgb_db"], "valid_n95": mva["norm_p95_deg"],
        }

        s_res = {}
        for rsc in (2, 1):
            rb = TC.encode_fntc_b0_slot(tgt, seed=17, r0_scale=rsc, steps=2000, block_backend="bc7", bc7_profile="basic", valid_uv_mask=val)
            mvb = TC.evaluate_8ch_slot_metrics(tgt[val], rb["decoded_8ch_u8"][val]) if val.any() else rb
            s_res[rsc] = {
                "kind": "fntc_b", "w": res, "h": res, "r0": rb["r0"], "r1": rb["r1"], "dedup_key": (sig_key, rsc),
                "mips_f0": rb["mips_f0"], "mips_f1": rb["mips_f1"], "W_fp16": rb["W_fp16"],
                "valid_psnr_8ch": mvb["psnr_8ch_db"], "valid_psnr_rgb": mvb["psnr_rgb_db"], "valid_n95": mvb["norm_p95_deg"],
            }

        rd2 = TC.encode_fntc_b0_slot(
            tgt, seed=17, r0_scale=1, steps=2000, block_backend="bc7", bc7_profile="basic",
            geo_cond_uv=gsig["geo_uv"], valid_uv_mask=val, reduce_f1=True,
        )
        mvd2 = TC.evaluate_8ch_slot_metrics(tgt[val], rd2["decoded_8ch_u8"][val]) if val.any() else rd2
        d2_b = {
            "kind": "fntc_geocond", "w": res, "h": res, "r0": rd2["r0"], "r1": rd2["r1"], "dedup_key": (sig_key, "d2"),
            "mips_f0": rd2["mips_f0"], "mips_f1": rd2["mips_f1"], "W_fp16": rd2["W_fp16"],
            "valid_psnr_8ch": mvd2["psnr_8ch_db"], "valid_psnr_rgb": mvd2["psnr_rgb_db"], "valid_n95": mvd2["norm_p95_deg"],
        }

        sig_cache[sig_key] = {"ra": ra_b, "s2": s_res[2], "s1": s_res[1], "d2": d2_b}
        ra_bundles[sid] = dict(ra_b)
        rb_bundles[2][sid] = dict(s_res[2])
        rb_bundles[1][sid] = dict(s_res[1])
        d2_bundles[sid] = dict(d2_b)

    print(f"  [{name}] PBR slots={len(pbr_slots)} -> Unique image triplets={len(sig_cache)}", flush=True)

    rows = []
    configs = [
        (f"{name}_RouteA_{res}", "A", g_trad, ra_bundles),
        (f"{name}_RouteB_s2_{res}", "B_s2", g_trad, rb_bundles[2]),
        (f"{name}_RouteB_s1_{res}", "B_s1", g_trad, rb_bundles[1]),
        (f"{name}_RouteC_s2_{res}", "C_s2", g_nsc12, rb_bundles[2]),
        (f"{name}_RouteC_s1_{res}", "C_s1", g_nsc12, rb_bundles[1]),
        (f"{name}_RouteD2_{res}", "D2", g_nsc12, d2_bundles),
    ]
    for pname, rtag, gr, sb in configs:
        rec = WC.pack_eval_record(
            scene, mo, ren, refs, cams_per_pose, pkg_dir, fig_dir,
            pname, rtag, res, gr, sb, aux_bundles, holo_bundles, geo_meta,
            save_renders=(name in ("FireDragon", "Beast") and rtag in ("A", "C_s1", "D2")),
        )
        rec["asset"] = name
        rec["n_pbr_slots"] = len(pbr_slots)
        rec["n_unique_triplets"] = len(sig_cache)
        rows.append(rec)
    return rows


def main():
    run_dir = REPO / "runs/nsc13-20261222T041000Z"
    pkg_dir = run_dir / "packages_heldout"
    fig_dir = run_dir / "figures/heldout_renders"
    m_dir = run_dir / "metrics"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    mo = M12.MeshOpt(str(run_dir / "build/meshoptimizer.dll"))
    ctx = gl.create_standalone_context(require=430)
    ren = PR.PBRSceneRenderer(ctx, 1024, 1024)

    all_rows = []
    for hname in ("SWAT", "WarriorGirl", "FireDragon", "Beast"):
        hp = REPO / "data/nsc13/ready" / f"{hname}.glb"
        if not hp.exists():
            hp = REPO / "data/nsc13" / f"{hname}.glb"
        sc = GS.load_glb_scene(hname, hp)
        all_rows.extend(eval_asset(hname, sc, mo, ren, ctx, pkg_dir, fig_dir, res=1024))
        with (m_dir / "heldout_packages.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(all_rows[0])); w.writeheader(); w.writerows(all_rows)

    ren.release(); ctx.release()
    print("\n[Heldout Complete]", flush=True)


if __name__ == "__main__":
    main()
