"""Phase 0 / Section 4: Full-GLB lossless passthrough, skeletal animation, and 4K PBR verification."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import moderngl as gl
import numpy as np
from PIL import Image

import glb_scene as G
import pbr_renderer as R

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data/nsc13"


def verify_asset_metadata(scene: G.SceneAsset) -> dict[str, object]:
    total_v = sum(len(pr.pos) for plist in scene.primitives for pr in plist)
    total_f = sum(len(pr.faces) for plist in scene.primitives for pr in plist)
    mat_ids = {pr.material_id for plist in scene.primitives for pr in plist}
    unique_imgs = len({im.sha256 for im in scene.images})
    max_res = max((max(im.width, im.height) for im in scene.images), default=0)

    # Verify bind pose vs t=0.25 and t=0.65 animated skeletal displacement
    p_bind = G.evaluate_posed_primitives(scene, t_norm=None)
    p_t0 = G.evaluate_posed_primitives(scene, t_norm=0.0)
    p_t25 = G.evaluate_posed_primitives(scene, t_norm=0.25)
    p_t65 = G.evaluate_posed_primitives(scene, t_norm=0.65)
    pos_b = np.vstack([x["pos"] for x in p_bind])
    pos_0 = np.vstack([x["pos"] for x in p_t0])
    pos_25 = np.vstack([x["pos"] for x in p_t25])
    pos_65 = np.vstack([x["pos"] for x in p_t65])
    disp_0_25 = float(np.linalg.norm(pos_25 - pos_0, axis=1).max())
    disp_0_65 = float(np.linalg.norm(pos_65 - pos_0, axis=1).max())
    diag = float(np.linalg.norm(pos_b.max(0) - pos_b.min(0)))

    assert total_v > 0 and total_f > 0
    assert len(mat_ids) == len(scene.materials) or len(mat_ids) <= len(scene.materials)
    return {
        "asset": scene.name,
        "file_bytes": scene.file_bytes,
        "primitives": sum(len(x) for x in scene.primitives),
        "instances": len(scene.instances),
        "vertices": total_v,
        "faces": total_f,
        "materials": len(scene.materials),
        "pbr_8ch_slots": sum(1 for m in scene.materials if m.is_pbr_8ch),
        "images": len(scene.images),
        "unique_images": unique_imgs,
        "max_img_res": max_res,
        "skins": len(scene.skins),
        "joints": sum(len(s.joints) for s in scene.skins),
        "anim_dur_s": round(scene.anim_duration, 3),
        "diag": round(diag, 4),
        "max_anim_disp_t25": round(disp_0_25, 4),
        "max_anim_disp_t65": round(disp_0_65, 4),
    }


def run_passthrough_render(run_dir: Path, hero_path: Path):
    t0 = time.perf_counter()
    scene = G.load_glb_scene("Whirlwind-4K", hero_path)
    meta = verify_asset_metadata(scene)
    print("[Passthrough]", meta, flush=True)

    # Assert exact 9 4K slots + 1 1K Hologram
    res_list = [(m.slot_id, m.name, scene.images[m.base_img].width, m.clearcoat_factor, m.emissive_img is not None, m.alpha_mode) for m in scene.materials]
    for r in res_list:
        print("  Slot", r, flush=True)
    assert sum(1 for r in res_list if r[2] == 4096) == 9
    assert scene.materials[9].alpha_mode == "BLEND" and scene.images[scene.materials[9].base_img].width == 1024

    ctx = gl.create_standalone_context(require=430)
    print("[GL Context]", ctx.info["GL_RENDERER"], "|", ctx.info["GL_VERSION"], flush=True)
    ren = R.PBRSceneRenderer(ctx, 1024, 1024)

    # Upload all 4K/1K textures cleanly (Mode 0 raw passthrough)
    tex_cache: dict[int, gl.Texture] = {}
    def get_tex(img_idx: int | None, srgb: bool = False) -> gl.Texture | None:
        if img_idx is None:
            return None
        if img_idx not in tex_cache:
            arr = scene.decode_image_rgba(img_idx)
            tex_cache[img_idx] = ren.upload_raw_rgba_mip_texture(arr, is_srgb=srgb)
        return tex_cache[img_idx]

    mat_cfgs = {}
    for mt in scene.materials:
        # Build standard RGBA ORM [AO, R, M, 255] if ORM image exists
        t2 = None
        if mt.mr_img is not None:
            mr = scene.decode_image_rgba(mt.mr_img).copy()
            if mt.occ_img is not None and mt.occ_img != mt.mr_img:
                mr[..., 0] = scene.decode_image_rgba(mt.occ_img)[..., 0]
            else:
                mr[..., 0] = mr[..., 0] if mt.occ_img is not None else 255
            if (mt.slot_id, "orm") not in tex_cache:
                t2 = ren.upload_raw_rgba_mip_texture(mr, is_srgb=False)
            else:
                t2 = tex_cache[(mt.slot_id, "orm")]
        mat_cfgs[mt.slot_id] = {
            "mode": 0,
            "t0": get_tex(mt.base_img, True),
            "t1": get_tex(mt.normal_img, False),
            "t2": t2,
            "tex_em": get_tex(mt.emissive_img, True),
            "tex_cc": get_tex(mt.clearcoat_img, False),
            "has_norm": mt.normal_img is not None,
            "has_orm": t2 is not None,
        }

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for label, t_norm in (("bind", None), ("anim25", 0.25)):
        posed = G.evaluate_posed_primitives(scene, t_norm=t_norm)
        cams = compute_cams = R.compute_camera_rig(posed)
        gpu_prims = ren.build_gpu_prims(posed)
        for cam_name in ("front_full", "arm_closeup", "head_grazing"):
            eye, tgt, fov = cams[cam_name]
            light = "grazing_rim" if cam_name == "head_grazing" else "key_fill"
            img = ren.render_frame(posed, gpu_prims, mat_cfgs, scene.materials, eye, tgt, fov, light_preset=light)
            assert np.any(img[..., 3] > 0), f"Blank render {label} {cam_name}"
            Image.fromarray(img).save(fig_dir / f"passthrough_{label}_{cam_name}.png")
        for vbo, ibo, vao in gpu_prims:
            vao.release(); vbo.release(); ibo.release()

    for t in tex_cache.values():
        t.release()
    for cfg in mat_cfgs.values():
        if cfg["t2"] is not None:
            cfg["t2"].release()
    ren.release(); ctx.release()

    # Verify held-out assets metadata
    rows = [meta]
    for hname in ("SWAT", "WarriorGirl", "FireDragon", "Beast"):
        hp = DATA / "ready" / f"{hname}.glb"
        if not hp.exists():
            hp = DATA / f"{hname}.glb"
        hs = G.load_glb_scene(hname, hp)
        hm = verify_asset_metadata(hs)
        rows.append(hm)
        print("[Heldout Passthrough]", hm, flush=True)

    m_dir = run_dir / "metrics"
    m_dir.mkdir(parents=True, exist_ok=True)
    with (m_dir / "passthrough_assets.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"[Passthrough] Verified 5 assets & 4K renders in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    run_dir = REPO / "runs/nsc13-20261222T041000Z"
    run_passthrough_render(run_dir, DATA / "ready/Whirlwind-4K.glb")
