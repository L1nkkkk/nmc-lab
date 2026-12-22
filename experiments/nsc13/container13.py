"""Standalone single-file .ns13 deliverable container packer & verifying decoder.

Ensures:
- Complete character asset in ONE self-contained binary file (geometry + attrs + skins + animations
  + deduplicated PBR/FNTC texture bundles + shared aux Emissive/Clearcoat/Hologram maps).
- Zero raw unreferenced bloat; exact disk file size == wire + container size.
- CRC32 integrity + strict bounds checks so any truncated/corrupted byte raises ValueError cleanly.
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

import glb_scene as GS
import geom_codecs as GC


MAGIC = b"NS13"
VERSION = 1


def _pack_blob(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


def _unpack_blob(mv: memoryview, off: int) -> tuple[bytes, int]:
    if off + 4 > len(mv):
        raise ValueError("Truncated .ns13 length prefix")
    (n,) = struct.unpack_from("<I", mv, off)
    off += 4
    if off + n > len(mv):
        raise ValueError(f"Truncated .ns13 chunk: need {n} bytes at {off}, have {len(mv) - off}")
    return bytes(mv[off : off + n]), off + n


def _pack_mip_list(mips: list[bytes], zstd_level: int = 9) -> bytes:
    parts = [struct.pack("<H", len(mips))]
    for m in mips:
        parts.append(_pack_blob(m))
    raw = b"".join(parts)
    return zstd.ZstdCompressor(level=zstd_level).compress(raw)


def _unpack_mip_list(comp: bytes) -> list[bytes]:
    if not comp:
        return []
    raw = zstd.ZstdDecompressor().decompress(comp)
    mv = memoryview(raw)
    if len(mv) < 2:
        raise ValueError("Corrupt mip list header")
    (cnt,) = struct.unpack_from("<H", mv, 0)
    off = 2
    out = []
    for _ in range(cnt):
        b, off = _unpack_blob(mv, off)
        out.append(b)
    if off != len(mv):
        raise ValueError("Trailing bytes inside mip list")
    return out


def pack_ns13_container(
    scene: GS.SceneAsset,
    route_tag: str,
    geom_res: dict[str, Any],
    slot_bundles: dict[int, dict[str, Any]],
    aux_bundles: dict[int, dict[str, Any]],
    hologram_bundles: dict[int, list[bytes]],
    res: int,
    zstd_level: int = 9,
) -> bytes:
    """Pack complete character deliverable into ONE standalone .ns13 binary blob."""
    # Deduplicate shared texture bundles across material slots (crucial for Beast 17->1 sharing!)
    unique_tex: list[dict[str, Any]] = []
    slot_to_uid: dict[int, int] = {}
    key_to_uid: dict[Any, int] = {}

    for m in scene.materials:
        sid = m.slot_id
        if m.is_pbr_8ch and sid in slot_bundles:
            # Share by (base_img, normal_img, mr_img, occ_img) ONLY when slot_bundles point to identical payload signature
            sb = slot_bundles[sid]
            sig = sb.get("dedup_key", sid)
            if sig not in key_to_uid:
                key_to_uid[sig] = len(unique_tex)
                unique_tex.append(sb)
            slot_to_uid[sid] = key_to_uid[sig]

    prims_flat = [pr for plist in scene.primitives for pr in plist]
    manifest = {
        "scene": scene.name,
        "route": route_tag,
        "res": int(res),
        "geom_variant": geom_res["variant"],
        "q_bits": int(geom_res["q_bits"]),
        "n_materials": len(scene.materials),
        "n_meshes": len(scene.primitives),
        "slot_to_uid": {str(k): int(v) for k, v in slot_to_uid.items()},
        "instances": [{"node": int(i.node_id), "mesh": int(i.mesh_id), "skin": None if i.skin_id is None else int(i.skin_id)} for i in scene.instances],
        "prim_meta": [{"mesh": int(p.mesh_id), "prim": int(p.prim_id), "mat": int(p.material_id), "name": p.name} for p in prims_flat],
        "anim_interps": [s.interpolation for s in scene.anim_samplers],
        "geom_stats": {
            "pos_idx_bytes": int(geom_res["pos_idx_bytes"]),
            "attrs_skin_anim_bytes": int(geom_res["invariant_bytes"]),
            "repair_bytes": int(geom_res["repair_bytes"]),
            "total_geom_bytes": int(geom_res["total_geom_pkg_bytes"]),
        },
        "mat_meta": [
            {
                "slot_id": int(m.slot_id),
                "name": m.name,
                "alpha_mode": m.alpha_mode,
                "alpha_cutoff": float(m.alpha_cutoff),
                "double_sided": bool(m.double_sided),
                "base_color_factor": m.base_color_factor.tolist(),
                "metallic_factor": float(m.metallic_factor),
                "roughness_factor": float(m.roughness_factor),
                "emissive_factor": m.emissive_factor.tolist(),
                "normal_scale": float(m.normal_scale),
                "occlusion_strength": float(m.occlusion_strength),
                "clearcoat_factor": float(m.clearcoat_factor),
                "clearcoat_roughness": float(m.clearcoat_roughness),
                "is_pbr_8ch": bool(m.is_pbr_8ch),
            }
            for m in scene.materials
        ],
    }

    payload_parts = [_pack_blob(json.dumps(manifest, separators=(",", ":")).encode("utf-8"))]
    payload_parts.append(_pack_blob(geom_res["pkg_bytes"]))

    # Serialize unique texture bundles
    payload_parts.append(struct.pack("<H", len(unique_tex)))
    for tb in unique_tex:
        kind = tb["kind"]  # "route_a" | "fntc_b" | "fntc_geocond"
        kb = kind.encode("ascii")
        payload_parts.append(struct.pack("<B", len(kb)) + kb)
        if kind == "route_a":
            payload_parts.append(struct.pack("<HH", int(tb["w"]), int(tb["h"])))
            payload_parts.append(_pack_blob(_pack_mip_list(tb["mips_base_bc7"], zstd_level)))
            payload_parts.append(_pack_blob(_pack_mip_list(tb["mips_orm_bc7"], zstd_level)))
            payload_parts.append(_pack_blob(_pack_mip_list(tb["mips_norm_bc5"], zstd_level)))
        else:
            payload_parts.append(struct.pack("<HHHHB", int(tb["w"]), int(tb["h"]), int(tb["r0"]), int(tb["r1"]), 1 if kind == "fntc_geocond" else 0))
            payload_parts.append(_pack_blob(_pack_mip_list(tb["mips_f0"], zstd_level)))
            payload_parts.append(_pack_blob(_pack_mip_list(tb["mips_f1"], zstd_level)))
            payload_parts.append(_pack_blob(tb["W_fp16"].astype("<f2").tobytes()))

    # Aux Emissive + Clearcoat + Hologram per material slot
    payload_parts.append(struct.pack("<H", len(scene.materials)))
    for m in scene.materials:
        sid = m.slot_id
        ab = aux_bundles.get(sid, {})
        em_b = _pack_mip_list(ab["em_mips_bc7"], zstd_level) if ab.get("em_mips_bc7") else b""
        cc_b = _pack_mip_list(ab["cc_mips_bc4"], zstd_level) if ab.get("cc_mips_bc4") else b""
        ho_b = _pack_mip_list(hologram_bundles[sid], zstd_level) if sid in hologram_bundles else b""
        payload_parts.append(_pack_blob(em_b))
        payload_parts.append(_pack_blob(cc_b))
        payload_parts.append(_pack_blob(ho_b))

    payload = b"".join(payload_parts)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack("<4sHI", MAGIC, VERSION, crc)
    return header + payload


def decode_ns13_container(blob: bytes) -> dict[str, Any]:
    """Decode & strictly verify standalone .ns13 container bytes."""
    if len(blob) < 10:
        raise ValueError("Truncated .ns13 header")
    magic, ver, expected_crc = struct.unpack_from("<4sHI", blob, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"Invalid .ns13 magic/version: {magic!r} v{ver}")
    payload = memoryview(blob)[10:]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"Corrupt .ns13 CRC32: expected {expected_crc:#010x}, got {actual_crc:#010x}")

    off = 0
    man_b, off = _unpack_blob(payload, off)
    manifest = json.loads(man_b.decode("utf-8"))
    geom_blob, off = _unpack_blob(payload, off)

    if off + 2 > len(payload):
        raise ValueError("Truncated unique_tex count")
    (n_utex,) = struct.unpack_from("<H", payload, off)
    off += 2
    unique_tex: list[dict[str, Any]] = []
    for _ in range(n_utex):
        if off + 1 > len(payload):
            raise ValueError("Truncated kind len")
        klen = payload[off]; off += 1
        kind = bytes(payload[off : off + klen]).decode("ascii"); off += klen
        if kind == "route_a":
            w, h = struct.unpack_from("<HH", payload, off); off += 4
            mb, off = _unpack_blob(payload, off)
            mo, off = _unpack_blob(payload, off)
            mn, off = _unpack_blob(payload, off)
            unique_tex.append({
                "kind": kind, "w": w, "h": h,
                "mips_base_bc7": _unpack_mip_list(mb),
                "mips_orm_bc7": _unpack_mip_list(mo),
                "mips_norm_bc5": _unpack_mip_list(mn),
            })
        else:
            w, h, r0, r1, is_geo = struct.unpack_from("<HHHHB", payload, off); off += 9
            mf0, off = _unpack_blob(payload, off)
            mf1, off = _unpack_blob(payload, off)
            wb, off = _unpack_blob(payload, off)
            in_dim = 12 if is_geo else 8
            W_fp16 = np.frombuffer(wb, dtype="<f2").reshape(in_dim + 1, 8).copy()
            unique_tex.append({
                "kind": kind, "w": w, "h": h, "r0": r0, "r1": r1,
                "is_geo": bool(is_geo),
                "mips_f0": _unpack_mip_list(mf0),
                "mips_f1": _unpack_mip_list(mf1),
                "W_fp16": W_fp16,
            })

    (n_mats,) = struct.unpack_from("<H", payload, off); off += 2
    aux_decoded: dict[int, dict[str, Any]] = {}
    for sid in range(n_mats):
        em_c, off = _unpack_blob(payload, off)
        cc_c, off = _unpack_blob(payload, off)
        ho_c, off = _unpack_blob(payload, off)
        aux_decoded[sid] = {
            "em_mips_bc7": _unpack_mip_list(em_c) if em_c else None,
            "cc_mips_bc4": _unpack_mip_list(cc_c) if cc_c else None,
            "ho_mips_bc7": _unpack_mip_list(ho_c) if ho_c else None,
        }

    if off != len(payload):
        raise ValueError(f"Trailing bytes in .ns13 container: {len(payload) - off}")

    slot_to_uid = {int(k): int(v) for k, v in manifest["slot_to_uid"].items()}
    return {
        "manifest": manifest,
        "geom_blob": geom_blob,
        "unique_tex": unique_tex,
        "slot_to_uid": slot_to_uid,
        "aux_decoded": aux_decoded,
        "total_bytes": len(blob),
    }


def save_ns13(path: Path, blob: bytes) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return len(blob)


def load_ns13(path: Path) -> dict[str, Any]:
    return decode_ns13_container(path.read_bytes())
