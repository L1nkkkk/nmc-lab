"""Standalone .ns13 container -> Scene reconstruction -> OpenGL 4.30 PBR render -> Multi-pose/camera fidelity metrics.

Does NOT touch original .glb during playback/decode; also provides strict truncation/corruption validation.
"""

from __future__ import annotations

import math
from typing import Any

import moderngl as gl
import numpy as np

import container13 as C13
import geom_codecs as GC
import glb_scene as GS
import joint_nsc as JN
import pbr_renderer as PR


GL_COMPRESSED_RGBA_BPTC_UNORM = 0x8E8C
GL_COMPRESSED_RG_RGTC2 = 0x8DBD
GL_COMPRESSED_RED_RGTC1 = 0x8DBB


def _decode_scene_asset_from_ns13(dec_ns13: dict[str, Any], mo) -> GS.SceneAsset:
    """Reconstruct a complete, poseable SceneAsset purely from decoded .ns13 container bytes."""
    man = dec_ns13["manifest"]
    g = GC.decode_scene_geometry(mo, dec_ns13["geom_blob"], man["geom_variant"])
    meta = g["meta"]

    materials: list[GS.MaterialSlot] = []
    for mm in man["mat_meta"]:
        materials.append(GS.MaterialSlot(
            slot_id=int(mm["slot_id"]),
            name=mm["name"],
            alpha_mode=mm["alpha_mode"],
            alpha_cutoff=float(mm["alpha_cutoff"]),
            double_sided=bool(mm["double_sided"]),
            base_color_factor=np.array(mm["base_color_factor"], dtype=np.float32),
            metallic_factor=float(mm["metallic_factor"]),
            roughness_factor=float(mm["roughness_factor"]),
            emissive_factor=np.array(mm["emissive_factor"], dtype=np.float32),
            normal_scale=float(mm["normal_scale"]),
            occlusion_strength=float(mm["occlusion_strength"]),
            clearcoat_factor=float(mm["clearcoat_factor"]),
            clearcoat_roughness=float(mm["clearcoat_roughness"]),
            base_img=None, normal_img=None, mr_img=None, occ_img=None, emissive_img=None, clearcoat_img=None,
            is_pbr_8ch=bool(mm["is_pbr_8ch"]),
        ))

    n_meshes = int(man["n_meshes"])
    prims_nested: list[list[GS.PrimitiveMesh]] = [[] for _ in range(n_meshes)]
    for pd, pm in zip(g["prims"], man["prim_meta"]):
        prims_nested[pm["mesh"]].append(GS.PrimitiveMesh(
            mesh_id=int(pm["mesh"]),
            prim_id=int(pm["prim"]),
            name=pm["name"],
            material_id=int(pm["mat"]),
            pos=pd["pos"],
            faces=pd["faces"],
            normals=pd["normals"],
            uv0=pd["uv0"],
            uv1=None,
            tangents=pd["tangents"],
            joints=pd["joints"],
            weights=pd["weights"],
            has_tangents_src=True,
        ))

    instances = [
        GS.MeshInstance(
            node_id=int(i["node"]),
            mesh_id=int(i["mesh"]),
            skin_id=i["skin"],
            world_matrix=np.eye(4, dtype=np.float64),
        )
        for i in man["instances"]
    ]
    skins = [
        GS.SkinData(joints=list(sk["joints"]), inverse_bind_matrices=ibm)
        for sk, ibm in zip(meta["skins"], g["skin_ibms"])
    ]
    anim_samplers = [
        GS.AnimSamplerData(times=s["times"], values=s["values"], interpolation=interp)
        for s, interp in zip(g["anim_samplers"], man["anim_interps"])
    ]
    anim_channels = [
        GS.AnimChannel(node_id=int(c["node"]), path=c["path"], sampler_idx=int(c["sampler"]))
        for c in meta["anim_channels"]
    ]

    return GS.SceneAsset(
        name=man["scene"],
        path=GS.Path("decoded.ns13") if hasattr(GS, "Path") else None,  # type: ignore[arg-type]
        file_bytes=dec_ns13["total_bytes"],
        file_sha256="",
        nodes=meta["nodes"],
        root_nodes=meta["root_nodes"],
        primitives=prims_nested,
        instances=instances,
        materials=materials,
        images=[],
        skins=skins,
        anim_samplers=anim_samplers,
        anim_channels=anim_channels,
        anim_duration=float(meta["anim_dur"]),
    )


def upload_ns13_gpu_materials(
    ren: PR.PBRSceneRenderer,
    scene_dec: GS.SceneAsset,
    dec_ns13: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], list[gl.Texture]]:
    """Upload compressed BC7/BC5/BC4 mipmaps + FNTC FP16 weights (+ decoded G_uv if mode=2) to VRAM."""
    allocated_tex: list[gl.Texture] = []
    uid_gpu: dict[int, dict[str, Any]] = {}

    # Upload each deduplicated unique texture bundle once!
    for uid, tb in enumerate(dec_ns13["unique_tex"]):
        if tb["kind"] == "route_a":
            t0 = ren.upload_bc_compressed_mip_texture(tb["w"], tb["h"], tb["mips_base_bc7"], GL_COMPRESSED_RGBA_BPTC_UNORM)
            t1 = ren.upload_bc_compressed_mip_texture(tb["w"], tb["h"], tb["mips_norm_bc5"], GL_COMPRESSED_RG_RGTC2)
            t2 = ren.upload_bc_compressed_mip_texture(tb["w"], tb["h"], tb["mips_orm_bc7"], GL_COMPRESSED_RGBA_BPTC_UNORM)
            allocated_tex.extend([t0, t1, t2])
            uid_gpu[uid] = {"mode": 0, "t0": t0, "t1": t1, "t2": t2, "has_norm": True, "has_orm": True}
        else:
            t0 = ren.upload_bc_compressed_mip_texture(tb["r0"], tb["r0"], tb["mips_f0"], GL_COMPRESSED_RGBA_BPTC_UNORM)
            t1 = ren.upload_bc_compressed_mip_texture(tb["r1"], tb["r1"], tb["mips_f1"], GL_COMPRESSED_RGBA_BPTC_UNORM)
            allocated_tex.extend([t0, t1])
            W = tb["W_fp16"].astype(np.float32)  # [in_dim + 1, 8] -> transpose per out channel [8, in_dim+1]
            w0 = W[0:4, :].T.copy()
            w1 = W[4:8, :].T.copy()
            bias = W[-1, :].copy()
            entry: dict[str, Any] = {
                "mode": 2 if tb["is_geo"] else 1,
                "t0": t0, "t1": t1, "w0": w0, "w1": w1, "bias": bias,
                "has_norm": True, "has_orm": True,
                "res": int(tb["w"]),
            }
            if tb["is_geo"]:
                entry["wg"] = W[8:12, :].T.copy()
            uid_gpu[uid] = entry

    mat_cfgs: dict[int, dict[str, Any]] = {}
    slot_to_uid = dec_ns13["slot_to_uid"]
    aux_dec = dec_ns13["aux_decoded"]

    for mt in scene_dec.materials:
        sid = mt.slot_id
        ax = aux_dec.get(sid, {})
        tex_em = None
        tex_cc = None
        if ax.get("em_mips_bc7"):
            # Recover root dimension from byte length of level 0
            n_blk = len(ax["em_mips_bc7"][0]) // 16
            ew = int(round(math.sqrt(n_blk))) * 4
            tex_em = ren.upload_bc_compressed_mip_texture(ew, ew, ax["em_mips_bc7"], GL_COMPRESSED_RGBA_BPTC_UNORM)
            allocated_tex.append(tex_em)
        if ax.get("cc_mips_bc4"):
            n_blk = len(ax["cc_mips_bc4"][0]) // 8
            cw = int(round(math.sqrt(n_blk))) * 4
            tex_cc = ren.upload_bc_compressed_mip_texture(cw, cw, ax["cc_mips_bc4"], GL_COMPRESSED_RED_RGTC1)
            allocated_tex.append(tex_cc)

        if mt.is_pbr_8ch and sid in slot_to_uid:
            base_cfg = dict(uid_gpu[slot_to_uid[sid]])
            if base_cfg["mode"] == 2:
                # Recompute G_uv cleanly ONLY from decoded geometry of scene_dec!
                gsig = JN.rasterize_uv_geometry_signals(scene_dec, sid, base_cfg["res"], ctx=ren.ctx, gutter_dilate=4)
                gu = np.rint(np.clip(gsig["geo_uv"], 0.0, 1.0) * 255.0).astype(np.uint8)
                t_geo = ren.upload_raw_rgba_mip_texture(gu, is_srgb=False)
                allocated_tex.append(t_geo)
                base_cfg["t2"] = t_geo
            else:
                base_cfg.setdefault("t2", None)
            base_cfg["tex_em"] = tex_em
            base_cfg["tex_cc"] = tex_cc
            mat_cfgs[sid] = base_cfg
        else:
            # Non-PBR-8ch (e.g. Hologram BLEND)
            t0 = None
            if ax.get("ho_mips_bc7"):
                n_blk = len(ax["ho_mips_bc7"][0]) // 16
                hw = int(round(math.sqrt(n_blk))) * 4
                t0 = ren.upload_bc_compressed_mip_texture(hw, hw, ax["ho_mips_bc7"], GL_COMPRESSED_RGBA_BPTC_UNORM)
                allocated_tex.append(t0)
            mat_cfgs[sid] = {
                "mode": 0, "t0": t0, "t1": None, "t2": None,
                "tex_em": tex_em, "tex_cc": tex_cc,
                "has_norm": False, "has_orm": False,
            }
    return mat_cfgs, allocated_tex


def eval_render_against_refs(
    ren: PR.PBRSceneRenderer,
    scene_dec: GS.SceneAsset,
    mat_cfgs: dict[int, dict[str, Any]],
    refs: dict[tuple[str, str, str], np.ndarray],
    cams_per_pose: dict[str, dict[str, tuple[np.ndarray, np.ndarray, float]]],
    save_prefix: str | None = None,
    save_dir=None,
) -> dict[str, Any]:
    """Render decoded standalone .ns13 across poses/cameras/lights and score against 4K passthrough refs."""
    from PIL import Image

    dev_psnrs, held_psnrs, all_psnrs = [], [], []
    all_ious, all_l1s = [], []
    dev_cams = {"front_full", "arm_closeup", "head_grazing"}
    pose_map = {"bind": None, "anim25": 0.25, "anim65": 0.65}

    for pose_lbl in ("bind", "anim25", "anim65"):
        posed = GS.evaluate_posed_primitives(scene_dec, t_norm=pose_map[pose_lbl])
        gpu_prims = ren.build_gpu_prims(posed)
        cams = cams_per_pose[pose_lbl]
        for (p2, cam_name, light), ref_img in refs.items():
            if p2 != pose_lbl:
                continue
            eye, tgt, fov = cams[cam_name]
            img = ren.render_frame(posed, gpu_prims, mat_cfgs, scene_dec.materials, eye, tgt, fov, light_preset=light)
            # Compute masked foreground RGB PSNR & silhouette IoU
            m_ref = ref_img[..., 3] > 127
            m_dec = img[..., 3] > 127
            inter = float(np.sum(m_ref & m_dec))
            union = float(np.sum(m_ref | m_dec))
            iou = inter / max(union, 1.0)
            all_ious.append(iou)
            # Full-frame RGB PSNR (white/dark-bg normalized cleanly)
            diff = (img[..., :3].astype(np.float32) - ref_img[..., :3].astype(np.float32)) / 255.0
            mse = float(np.mean(diff ** 2))
            psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
            l1 = float(np.mean(np.abs(diff)) * 255.0)
            all_psnrs.append(psnr)
            all_l1s.append(l1)
            if cam_name in dev_cams:
                dev_psnrs.append(psnr)
            else:
                held_psnrs.append(psnr)
            if save_prefix and save_dir is not None:
                Image.fromarray(img).save(save_dir / f"{save_prefix}_{pose_lbl}_{cam_name}_{light}.png")
        for vbo, ibo, vao in gpu_prims:
            vao.release(); vbo.release(); ibo.release()

    return {
        "render_dev_psnr_db": round(float(np.mean(dev_psnrs)), 3),
        "render_held_psnr_db": round(float(np.mean(held_psnrs)), 3) if held_psnrs else 0.0,
        "render_all_psnr_db": round(float(np.mean(all_psnrs)), 3),
        "render_min_psnr_db": round(float(np.min(all_psnrs)), 3),
        "render_l1_255": round(float(np.mean(all_l1s)), 3),
        "render_alpha_iou": round(float(np.mean(all_ious)), 5),
    }


def verify_corrupt_rejection(blob: bytes) -> bool:
    """Verify truncated & bit-flipped .ns13 blobs fail loudly with ValueError."""
    for bad in (blob[: len(blob) // 2], blob[:5], blob[:-1]):
        try:
            C13.decode_ns13_container(bad)
            return False
        except ValueError:
            pass
    flipped = bytearray(blob)
    flipped[min(len(flipped) - 1, 200)] ^= 0xFF
    try:
        C13.decode_ns13_container(bytes(flipped))
        return False
    except ValueError:
        return True
