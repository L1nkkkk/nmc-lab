"""NSC 13 Geometry & Invariant Rigged Scene Codecs (Trad-MeshOpt, PosDict, NSC12-PathB, GPU-AABB + FlipRepair)."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/nsc12"))
import container as N12
import mesh_ops as M12
import nsc12_codecs as C12
import glb_scene as GS


def _zstd_c(data: bytes, level: int = 9) -> bytes:
    return zstd.ZstdCompressor(level=level).compress(data)


def _zstd_d(blob: bytes) -> bytes:
    return zstd.ZstdDecompressor().decompress(blob)


def encode_octahedral(nrm: np.ndarray, bits: int = 10) -> np.ndarray:
    n = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    p = n[:, :2] / np.maximum(np.abs(n).sum(axis=1, keepdims=True), 1e-12)
    neg = n[:, 2] < 0
    sx = np.where(p[neg, 0] >= 0, 1.0, -1.0)
    sy = np.where(p[neg, 1] >= 0, 1.0, -1.0)
    p[neg] = np.column_stack([(1.0 - np.abs(p[neg, 1])) * sx, (1.0 - np.abs(p[neg, 0])) * sy])
    max_q = (1 << (bits - 1)) - 1
    return np.rint(np.clip(p, -1.0, 1.0) * max_q).astype("<i2")


def decode_octahedral(q: np.ndarray, bits: int = 10) -> np.ndarray:
    max_q = (1 << (bits - 1)) - 1
    f = q.astype(np.float32) / max_q
    x, y = f[:, 0], f[:, 1]
    z = 1.0 - np.abs(x) - np.abs(y)
    neg = z < 0
    x_n = np.where(neg, (1.0 - np.abs(y)) * np.where(x >= 0, 1.0, -1.0), x)
    y_n = np.where(neg, (1.0 - np.abs(x)) * np.where(y >= 0, 1.0, -1.0), y)
    v = np.stack([x_n, y_n, z], axis=1)
    return (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def pack_invariant_scene_data(scene: GS.SceneAsset, norm_bits: int = 12, uv_bits: int = 16) -> bytes:
    """Serialize & zstd-compress shared attributes, skins, IBMs, animations, and material descriptors.
    Paid identically by Routes A, B, C, and D!
    """
    buf = bytearray()
    # Header metadata JSON (node hierarchy, materials scalar fields, skins joints, anim metadata)
    meta = {
        "nodes": scene.nodes,
        "root_nodes": scene.root_nodes,
        "skins": [{"joints": s.joints} for s in scene.skins],
        "anim_channels": [{"node": c.node_id, "path": c.path, "sampler": c.sampler_idx} for c in scene.anim_channels],
        "anim_dur": scene.anim_duration,
        "materials": [
            {
                "name": m.name, "alpha": m.alpha_mode, "cutoff": m.alpha_cutoff, "dbl": m.double_sided,
                "bcf": m.base_color_factor.tolist(), "mf": m.metallic_factor, "rf": m.roughness_factor,
                "emf": m.emissive_factor.tolist(), "ns": m.normal_scale, "os": m.occlusion_strength,
                "ccf": m.clearcoat_factor, "ccr": m.clearcoat_roughness,
            }
            for m in scene.materials
        ],
    }
    meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    buf.extend(struct.pack("<I", len(meta_b)) + meta_b)

    # Skin IBMs & Animations
    buf.extend(struct.pack("<I", len(scene.skins)))
    for sk in scene.skins:
        ibm_b = sk.inverse_bind_matrices.astype("<f4").tobytes()
        buf.extend(struct.pack("<I", len(ibm_b)) + ibm_b)
    buf.extend(struct.pack("<I", len(scene.anim_samplers)))
    for smp in scene.anim_samplers:
        t_b = smp.times.astype("<f4").tobytes()
        v_b = smp.values.astype("<f4").tobytes()
        buf.extend(struct.pack("<II", len(t_b), len(v_b)) + t_b + v_b)

    # Per-primitive quantized non-position attributes (Oct12 normal, tangent, Q16 UV0, JOINTS_0, WEIGHTS_0)
    prims = [pr for plist in scene.primitives for pr in plist]
    buf.extend(struct.pack("<BBH", norm_bits, uv_bits, len(prims)))
    uv_max = (1 << uv_bits) - 1
    for pr in prims:
        nq = encode_octahedral(pr.normals, norm_bits)
        # Tangent packed as octahedral unit direction + 1-bit handedness inside uint16
        tq = encode_octahedral(pr.tangents[:, :3], 10)
        hand = (pr.tangents[:, 3] < 0).astype(np.uint8)
        lo_uv = pr.uv0.min(0)
        sp_uv = np.maximum(pr.uv0.max(0) - lo_uv, 1e-8)
        uvq = np.rint(np.clip((pr.uv0 - lo_uv) / sp_uv, 0.0, 1.0) * uv_max).astype("<u2")
        buf.extend(lo_uv.astype("<f4").tobytes() + sp_uv.astype("<f4").tobytes())
        buf.extend(nq.tobytes() + tq.tobytes() + np.packbits(hand, bitorder="little").tobytes() + uvq.tobytes())
        has_sk = 1 if (pr.joints is not None and pr.weights is not None) else 0
        buf.append(has_sk)
        if has_sk:
            wq = np.rint(np.clip(pr.weights, 0.0, 1.0) * 255.0).astype("<u1")
            # joints as uint8 if max < 256 else uint16
            j_max = int(pr.joints.max()) if len(pr.joints) else 0
            j_u8 = 1 if j_max < 256 else 0
            buf.append(j_u8)
            j_b = pr.joints.astype("<u1").tobytes() if j_u8 else pr.joints.astype("<u2").tobytes()
            buf.extend(j_b + wq.tobytes())

    return _zstd_c(bytes(buf), level=9)


def _posdict_encode_prim(mo: M12.MeshOpt, pos: np.ndarray, faces: np.ndarray, q_bits: int = 16, mpara: bool = True) -> bytes:
    """Reusable position_dict (seam Q16 deduplication) + optional mpara residual + zstd."""
    lo = pos.min(0).astype(np.float64)
    sp = np.maximum(pos.max(0).astype(np.float64) - lo, 1e-12)
    levels = (1 << q_bits) - 1
    q = np.rint(np.clip((pos.astype(np.float64) - lo) / sp, 0.0, 1.0) * levels).astype("<u2")
    scale = np.concatenate([lo, sp / levels]).astype("<f4")
    n = len(q)

    ib = N12.encode_index_section(mo, faces, n, N12.CONTRACT_RENDER_EQUIV)
    f_dec, _ = N12.decode_index_section(mo, ib)

    _, I, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    first_pos = np.sort(I)
    dup = I[inv] != np.arange(n)
    last = {}
    delta = []
    for i, k in enumerate(inv):
        if k in last:
            delta.append(i - last[k])
        last[k] = i
    by_first = inv[first_pos].argsort().astype("<u4")
    ref = by_first[inv]
    u = q[first_pos]

    mask_b = _zstd_c(np.packbits(dup, bitorder="little").tobytes())
    idx_b = _zstd_c(np.array(delta, dtype="<u4").view("u1").reshape(-1, 4).T.tobytes())
    if mpara:
        adj, et = M12.build_topology(len(u), ref[f_dec])
        order = np.arange(len(u), dtype=np.int32)
        _, p, nb, tri = M12.precompute_causal_context(len(u), ref[f_dec], adj, et, order)
        err = np.empty(u.shape, dtype=np.int64)
        for t in range(len(u)):
            err[t] = u[t].astype(np.int64) - C12.predict_step(u, t, order, p, nb, tri, island_reset=False)
        raw_pos = C12.pack_byte_planes(C12.zigzag_encode_u16(err))
    else:
        raw_pos = C12.pack_byte_planes(u)
    pos_b = _zstd_c(raw_pos)
    meta = struct.pack("<B3xIIII", 1 if mpara else 0, len(u), len(mask_b), len(idx_b), len(pos_b))
    return N12.pack_ns12(n, len(f_dec), scale, N12.CONTRACT_RENDER_EQUIV, 200, N12.OUTER_ZSTD, {N12.SEC_INDEX: ib, N12.SEC_POS: meta + mask_b + idx_b + pos_b})


def _posdict_decode_prim(mo: M12.MeshOpt, blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, secs = N12.parse_ns12(blob)
    n = h["n_verts"]
    f_dec, _ = N12.decode_index_section(mo, secs[N12.SEC_INDEX])
    b = secs[N12.SEC_POS]
    mode, k, l1, l2, l3 = struct.unpack_from("<B3xIIII", b, 0)
    off = 20
    mask_b = b[off : off + l1]; off += l1
    idx_b = b[off : off + l2]; off += l2
    pos_b = b[off : off + l3]

    dup = np.unpackbits(np.frombuffer(_zstd_d(mask_b), "u1"), bitorder="little")[:n].astype(bool)
    rel = np.frombuffer(_zstd_d(idx_b), "u1").reshape(4, -1).T.copy().view("<u4").ravel()
    ref = np.empty(n, "<u4")
    ref[~dup] = np.arange(n - len(rel), dtype="<u4")
    for i, d in zip(np.flatnonzero(dup), rel):
        ref[i] = ref[i - int(d)]

    raw_u = _zstd_d(pos_b)
    if mode == 1:
        err = C12.zigzag_decode_i64(C12.unpack_byte_planes(raw_u, k))
        adj, et = M12.build_topology(k, ref[f_dec])
        order = np.arange(k, dtype=np.int32)
        _, p, nb, tri = M12.precompute_causal_context(k, ref[f_dec], adj, et, order)
        u = np.zeros((k, 3), dtype="<u2")
        for t in range(k):
            pred = C12.predict_step(u, t, order, p, nb, tri, island_reset=False)
            u[t] = ((pred + err[t]) & 0xFFFF).astype("<u2")
    else:
        u = C12.unpack_byte_planes(raw_u, k)

    q = u[ref]
    pos_dec = M12.dequantize_q16(q, h["scale"])
    return pos_dec, f_dec, q


def _flip_repair_patch(ref_pos: np.ndarray, dec_pos: np.ndarray, faces: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Identify any flipped/new-degenerate triangles after quantization & pack FP32 repair overrides."""
    fn_r, ra = M12.face_normals(ref_pos, faces)
    fn_d, da = M12.face_normals(dec_pos, faces)
    ok = ra > 1e-30
    bad = ok & (((fn_r * fn_d).sum(1) < 0.0) | (da <= 1e-30))
    if not np.any(bad):
        return b"", dec_pos
    vids = np.unique(faces[bad].ravel()).astype("<u4")
    # Also include coincident position duplicates so seams stay airtight
    _, _, inv = np.unique(np.round(ref_pos, 6), axis=0, return_index=True, return_inverse=True)
    bad_groups = set(inv[vids].tolist())
    all_vids = np.flatnonzero(np.isin(inv, list(bad_groups))).astype("<u4")
    fixed = dec_pos.copy()
    fixed[all_vids] = ref_pos[all_vids]
    patch = _zstd_c(struct.pack("<I", len(all_vids)) + all_vids.tobytes() + ref_pos[all_vids].astype("<f4").tobytes())
    return patch, fixed


def encode_scene_geometry(scene: GS.SceneAsset, mo: M12.MeshOpt, variant: str, q_bits: int = 16, apply_repair: bool = True) -> dict[str, Any]:
    """Encode ALL primitives of a scene cleanly using `variant`:
    - `trad_meshopt`: best of meshopt_v1 (raw / gate_f / spatial_sort) + zstd, OR simple_q + zstd
    - `trad_posdict`: position_dict (raw planes + zstd, zero mpara/NN)
    - `nsc12_pathB`: NSC 12 Path B (raw + mpara + planes + zstd)
    - `nsc12_posdict_mpara`: position_dict + mpara + planes + zstd
    - `gpu_aabb_B64`: GPU-parallel local_aabb_raw B=64 (cache_then_fetch order)
    Notice Q_bits != 16 applies quantization before encoding cleanly!
    """
    t0 = time.perf_counter()
    inv_blob = pack_invariant_scene_data(scene)
    prims = [pr for plist in scene.primitives for pr in plist]

    prim_blobs: list[bytes] = []
    repair_blobs: list[bytes] = []
    override_pos: dict[tuple[int, int], np.ndarray] = {}
    dec_faces: dict[tuple[int, int], np.ndarray] = {}
    tags_used: list[str] = []

    for pr in prims:
        if q_bits < 16:
            lo = pr.pos.min(0).astype(np.float64)
            sp = np.maximum(pr.pos.max(0).astype(np.float64) - lo, 1e-12)
            lv = (1 << q_bits) - 1
            p_src = (lo + np.rint(np.clip((pr.pos.astype(np.float64) - lo) / sp, 0.0, 1.0) * lv) * (sp / lv)).astype(np.float32)
        else:
            p_src = pr.pos

        if variant == "trad_meshopt":
            cands = []
            for ord_n in ("raw", "gate_f", "spatial_sort"):
                b = C12.encode_ns12_stream(mo, p_src, pr.faces, C12.CODEC_MESHOPT_V1, ord_n, N12.OUTER_ZSTD)
                cands.append((len(b), f"mo_{ord_n}_zstd", b))
            bq = C12.encode_ns12_stream(mo, p_src, pr.faces, C12.CODEC_RAW_Q16, "raw", N12.OUTER_ZSTD)
            cands.append((len(bq), "rawq_zstd", bq))
            _, tag, best_b = min(cands, key=lambda x: x[0])
            tags_used.append(tag)
            q_d, s_d, f_d, _ = C12.decode_ns12_stream(mo, best_b)
            p_dec = M12.dequantize_q16(q_d, s_d)
        elif variant == "trad_posdict":
            best_b = _posdict_encode_prim(mo, p_src, pr.faces, q_bits=q_bits, mpara=False)
            p_dec, f_d, _ = _posdict_decode_prim(mo, best_b)
            tags_used.append("posdict_raw")
        elif variant == "nsc12_pathB":
            best_b = C12.encode_ns12_stream(mo, p_src, pr.faces, C12.CODEC_MPARA_PLANES, "raw", N12.OUTER_ZSTD)
            q_d, s_d, f_d, _ = C12.decode_ns12_stream(mo, best_b)
            p_dec = M12.dequantize_q16(q_d, s_d)
            tags_used.append("pathB_mpara")
        elif variant == "nsc12_posdict_mpara":
            best_b = _posdict_encode_prim(mo, p_src, pr.faces, q_bits=q_bits, mpara=True)
            p_dec, f_d, _ = _posdict_decode_prim(mo, best_b)
            tags_used.append("posdict_mpara")
        elif variant == "gpu_aabb_B64":
            best_b = C12.encode_ns12_stream(mo, p_src, pr.faces, C12.CODEC_LOCAL_AABB_RAW, "cache_then_fetch", N12.OUTER_NONE, page_size=64)
            q_d, s_d, f_d, _ = C12.decode_ns12_stream(mo, best_b)
            p_dec = M12.dequantize_q16(q_d, s_d)
            tags_used.append("gpu_aabb_B64")
        else:
            raise ValueError(variant)

        prim_blobs.append(best_b)
        if apply_repair:
            rpatch, p_dec = _flip_repair_patch(pr.pos, p_dec, f_d)
        else:
            rpatch = b""
        repair_blobs.append(rpatch)
        override_pos[(pr.mesh_id, pr.prim_id)] = p_dec
        dec_faces[(pr.mesh_id, pr.prim_id)] = f_d

    # Package full geometry container cleanly with single-file length accounting
    pkg = bytearray(struct.pack("<4sBBI", b"N13G", q_bits, len(prim_blobs), len(inv_blob)))
    pkg.extend(inv_blob)
    for b, rp in zip(prim_blobs, repair_blobs):
        pkg.extend(struct.pack("<II", len(b), len(rp)) + b + rp)
    raw_pkg = bytes(pkg)
    pos_idx_bytes = sum(len(b) for b in prim_blobs)
    repair_bytes = sum(len(r) for r in repair_blobs)

    # Evaluate multi-pose Track B geometric fidelity vs original float32 scene
    pose_metrics = {}
    for pose_lbl, t_norm in (("bind", None), ("anim25", 0.25), ("anim65", 0.65)):
        posed_ref = GS.evaluate_posed_primitives(scene, t_norm=t_norm)
        posed_dec = GS.evaluate_posed_primitives(scene, t_norm=t_norm, override_pos=override_pos)
        all_r = np.vstack([x["pos"] for x in posed_ref])
        all_d = np.vstack([x["pos"] for x in posed_dec])
        diag = max(float(np.linalg.norm(all_r.max(0) - all_r.min(0))), 1e-8)
        err_ppm = np.linalg.norm(all_r - all_d, axis=1) * 1e6 / diag
        flips = 0
        new_deg = 0
        ang_num = 0.0
        ang_den = 0.0
        for xr, xd in zip(posed_ref, posed_dec):
            fn_r, ra = M12.face_normals(xr["pos"], xr["faces"])
            fn_d, da = M12.face_normals(xd["pos"], dec_faces[xd["key"]])
            ok = ra > 1e-30
            dots = np.sum(fn_r * fn_d, axis=1).clip(-1.0, 1.0)
            ang = np.degrees(np.arccos(dots))
            ang_num += float((ang[ok] * ra[ok]).sum())
            ang_den += float(ra[ok].sum())
            flips += int(np.sum(ok & (dots < 0.0)))
            new_deg += int(np.sum(ok & (da <= 1e-30)))
        pose_metrics[pose_lbl] = {
            "rms_ppm": float(np.sqrt(np.mean(err_ppm ** 2))),
            "p95_ppm": float(np.percentile(err_ppm, 95)),
            "p99_ppm": float(np.percentile(err_ppm, 99)),
            "max_ppm": float(err_ppm.max()),
            "area_norm_deg": ang_num / max(ang_den, 1e-12),
            "flips": flips,
            "new_deg": new_deg,
        }

    return {
        "variant": variant,
        "q_bits": q_bits,
        "repair": apply_repair,
        "encode_s": round(time.perf_counter() - t0, 2),
        "pos_idx_bytes": pos_idx_bytes,
        "repair_bytes": repair_bytes,
        "invariant_bytes": len(inv_blob),
        "total_geom_pkg_bytes": len(raw_pkg),
        "tags": tags_used,
        "pose_metrics": pose_metrics,
        "override_pos": override_pos,
        "dec_faces": dec_faces,
        "pkg_bytes": raw_pkg,
    }


def unpack_invariant_scene_data(inv_blob: bytes, prim_vert_counts: list[int]) -> dict[str, Any]:
    """Decode attributes, skins, IBMs, animations, and material descriptors from inv_blob."""
    raw = _zstd_d(inv_blob)
    mv = memoryview(raw)
    off = 0
    (meta_len,) = struct.unpack_from("<I", mv, off); off += 4
    meta = json.loads(bytes(mv[off : off + meta_len]).decode("utf-8")); off += meta_len

    (n_skins,) = struct.unpack_from("<I", mv, off); off += 4
    skin_ibms: list[np.ndarray] = []
    for sk in meta["skins"][:n_skins]:
        (ibm_len,) = struct.unpack_from("<I", mv, off); off += 4
        arr = np.frombuffer(mv[off : off + ibm_len], dtype="<f4").reshape(len(sk["joints"]), 4, 4).astype(np.float64)
        skin_ibms.append(arr); off += ibm_len

    (n_smp,) = struct.unpack_from("<I", mv, off); off += 4
    anim_samplers = []
    for _ in range(n_smp):
        t_len, v_len = struct.unpack_from("<II", mv, off); off += 8
        times = np.frombuffer(mv[off : off + t_len], dtype="<f4").copy(); off += t_len
        vals_raw = np.frombuffer(mv[off : off + v_len], dtype="<f4").copy(); off += v_len
        k = len(vals_raw) // max(len(times), 1)
        vals = vals_raw.reshape(len(times), k) if len(times) else vals_raw
        anim_samplers.append({"times": times, "values": vals})

    norm_bits, uv_bits, n_prims = struct.unpack_from("<BBH", mv, off); off += 4
    assert n_prims == len(prim_vert_counts), f"Prim count mismatch {n_prims} vs {len(prim_vert_counts)}"
    uv_max = float((1 << uv_bits) - 1)
    attrs = []
    for V in prim_vert_counts:
        lo_uv = np.frombuffer(mv[off : off + 8], dtype="<f4").copy(); off += 8
        sp_uv = np.frombuffer(mv[off : off + 8], dtype="<f4").copy(); off += 8
        nq = np.frombuffer(mv[off : off + V * 4], dtype="<i2").reshape(V, 2); off += V * 4
        tq = np.frombuffer(mv[off : off + V * 4], dtype="<i2").reshape(V, 2); off += V * 4
        hb_len = (V + 7) // 8
        hand_bits = np.unpackbits(np.frombuffer(mv[off : off + hb_len], dtype=np.uint8), bitorder="little")[:V]
        off += hb_len
        uvq = np.frombuffer(mv[off : off + V * 4], dtype="<u2").reshape(V, 2); off += V * 4
        normals = decode_octahedral(nq, norm_bits)
        tan3 = decode_octahedral(tq, 10)
        tangents = np.column_stack([tan3, np.where(hand_bits > 0, -1.0, 1.0)]).astype(np.float32)
        uv0 = (lo_uv + (uvq.astype(np.float32) / uv_max) * sp_uv).astype(np.float32)

        has_sk = mv[off]; off += 1
        joints = None
        weights = None
        if has_sk:
            j_u8 = mv[off]; off += 1
            j_bytes = V * 4 * (1 if j_u8 else 2)
            joints = np.frombuffer(mv[off : off + j_bytes], dtype="<u1" if j_u8 else "<u2").reshape(V, 4).astype(np.uint16)
            off += j_bytes
            wq = np.frombuffer(mv[off : off + V * 4], dtype="<u1").reshape(V, 4)
            weights = (wq.astype(np.float32) / 255.0)
            off += V * 4
        attrs.append({"normals": normals, "tangents": tangents, "uv0": uv0, "joints": joints, "weights": weights})

    return {"meta": meta, "skin_ibms": skin_ibms, "anim_samplers": anim_samplers, "attrs": attrs}


def decode_scene_geometry(mo: M12.MeshOpt, pkg_bytes: bytes, variant: str) -> dict[str, Any]:
    """Decode complete standalone geometry container (positions, faces, repaired vertices, attrs, skins, anims)."""
    mv = memoryview(pkg_bytes)
    magic, q_bits, n_prims, inv_len = struct.unpack_from("<4sBBI", mv, 0)
    assert magic == b"N13G", f"Invalid geometry magic {magic!r}"
    off = 10
    inv_blob = bytes(mv[off : off + inv_len]); off += inv_len

    prims_dec: list[dict[str, Any]] = []
    vert_counts: list[int] = []
    for _ in range(n_prims):
        b_len, rp_len = struct.unpack_from("<II", mv, off); off += 8
        b_blob = bytes(mv[off : off + b_len]); off += b_len
        rp_blob = bytes(mv[off : off + rp_len]); off += rp_len
        if variant in ("trad_posdict", "nsc12_posdict_mpara"):
            pos_d, f_d, _ = _posdict_decode_prim(mo, b_blob)
        else:
            q_d, s_d, f_d, _ = C12.decode_ns12_stream(mo, b_blob)
            pos_d = M12.dequantize_q16(q_d, s_d)
        if rp_blob:
            rp_raw = _zstd_d(rp_blob)
            (k_fix,) = struct.unpack_from("<I", rp_raw, 0)
            vids = np.frombuffer(rp_raw, dtype="<u4", count=k_fix, offset=4)
            fpos = np.frombuffer(rp_raw, dtype="<f4", count=k_fix * 3, offset=4 + k_fix * 4).reshape(k_fix, 3)
            pos_d = pos_d.copy()
            pos_d[vids] = fpos
        prims_dec.append({"pos": pos_d.astype(np.float32), "faces": f_d.astype(np.uint32)})
        vert_counts.append(len(pos_d))

    inv = unpack_invariant_scene_data(inv_blob, vert_counts)
    for pr, at in zip(prims_dec, inv["attrs"]):
        pr.update(at)
    return {"q_bits": q_bits, "prims": prims_dec, **inv}
