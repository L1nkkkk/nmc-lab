from dataclasses import replace
from pathlib import Path
import struct, json, hashlib
import numpy as np
import torch
import zstandard as zstd

import mesh14
import codec14
import network14


def welded_normals(pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals welded across coincident 3D seams."""
    v0 = pos[faces[:, 0]]
    v1 = pos[faces[:, 1]]
    v2 = pos[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pos, dtype=np.float64)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    key = np.round(pos.astype(np.float64) * 1e4).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    wn = np.zeros((inv.max() + 1, 3), dtype=np.float64)
    np.add.at(wn, inv, vn)
    norm = np.linalg.norm(wn, axis=1, keepdims=True)
    wn = np.where(norm > 1e-12, wn / np.maximum(norm, 1e-12), np.array([[0.0, 1.0, 0.0]]))
    return wn[inv].astype(np.float32)


def pn_refine(p, levels: int, radius_scale: float = 0.32, lock_boundary: bool = True):
    """Vlachos PN-Triangle curved 1:4 midpoint subdivision with seam-welded normals."""
    nv = len(p.pos)
    radius = np.zeros(nv, "f4")
    lod = np.zeros(nv, "f4")
    extent = max(float(np.linalg.norm(np.ptp(p.pos, axis=0))), 1e-8)
    center = (p.pos.max(0) + p.pos.min(0)) / 2
    for step in range(1, levels + 1):
        f = p.faces
        vn = welded_normals(p.pos, f)
        e = np.stack((f, np.roll(f, -1, axis=1)), axis=2).reshape(-1, 2)
        edges, inv, cnt = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
        ab, bc, ca = (inv.reshape(-1, 3) + len(p.pos)).astype(np.uint32).T
        a, b, c0 = f.T
        ff = np.stack(((a, ab, ca), (ab, b, bc), (ca, bc, c0), (ab, bc, ca)), axis=0)
        faces = ff.transpose(2, 0, 1).reshape(-1, 3).copy()

        p0 = p.pos[edges[:, 0]]
        p1 = p.pos[edges[:, 1]]
        n0 = vn[edges[:, 0]]
        n1 = vn[edges[:, 1]]
        d = p1 - p0
        length = np.linalg.norm(d, axis=1)
        mid = 0.5 * (p0 + p1) + 0.125 * (
            -np.sum(d * n0, axis=1, keepdims=True) * n0
            + np.sum(d * n1, axis=1, keepdims=True) * n1
        )
        pos_new = np.vstack((p.pos, mid.astype(np.float32)))
        mask = (cnt == 2) if lock_boundary else np.ones(len(edges), dtype=bool)
        radius = np.r_[radius, np.where(mask, radius_scale * length, 0.0)].astype("f4")
        lod = np.r_[lod, np.full(len(edges), step / 2, "f4")]

        def extend(x):
            return np.vstack((x, x[edges].mean(1))) if x is not None else None

        j, w = p.joints, p.weights
        if j is not None:
            jj, ww = mesh14.skin_midpoint(j, w, edges)
            j, w = np.vstack((j, jj)), np.vstack((w, ww))
        p = replace(
            p,
            pos=pos_new,
            faces=faces,
            uv0=extend(p.uv0),
            uv1=extend(p.uv1),
            joints=j,
            weights=w,
        )
    x = (p.pos - center) / extent
    features = [x, lod[:, None], radius[:, None] / extent]
    for w in (2, 8, 32):
        features.extend([np.sin(np.pi * w * x), np.cos(np.pi * w * x)])
    return p, radius[:, None], np.hstack(features).astype("f4")


def pn_carrier(base, mapping, levels: int, radius_scale: float = 0.32):
    refined, rad, desc, group, uv, faces = [], [], [], [], [], []
    offset = 0
    for pr in base:
        p, scale, attr = pn_refine(pr, levels, radius_scale=radius_scale)
        refined.append(p)
        rad.append(scale)
        desc.append(attr)
        uv.append(p.uv0)
        group.append(np.full(len(p.pos), mapping[p.material_id], np.int64))
        faces.append(p.faces.astype(np.int64) + offset)
        offset += len(p.pos)
    return refined, dict(
        pos=np.vstack([p.pos for p in refined]),
        radius=np.vstack(rad),
        feat=np.vstack(desc),
        group=np.concatenate(group),
        uv=np.vstack(uv),
        faces=np.vstack(faces),
    )


def build_refined_with_disp(base, delta: np.ndarray, levels: int, use_pn: bool = True, radius_scale: float = 0.32):
    """Apply midpoint displacement levels and limit_motion per primitive deterministically."""
    if delta is not None and len(delta) == 0:
        delta = None
    parts_out = []
    offset = 0
    damped_total = 0
    moved_total = 0
    rev_total = 0
    for pr in base:
        if levels == 0:
            parts_out.append(mesh14.build(pr, pr.pos))
            continue
        nv0 = len(pr.pos)
        p, scale, _ = pn_refine(pr, levels, radius_scale=radius_scale) if use_pn else mesh14.refine(pr, levels)
        v = p.pos.copy()
        if delta is not None:
            sub = np.clip(delta[offset : offset + len(v)], -scale, scale)
            # Vector norm clamp + exact mesh14.limit_motion fold guard
            mag = np.linalg.norm(sub, axis=1, keepdims=True)
            sub = np.where(mag > scale, sub * (scale / np.maximum(mag, 1e-12)), sub)
            sub[:nv0] = 0.0
            cand = v + sub.astype(np.float32)
            v, initial, damped = mesh14.limit_motion(p.pos, cand, p.faces)
            damped_total += int(damped)
            rev_total += int(initial)
            moved_total += int((np.linalg.norm(v - p.pos, axis=1) > 1e-7).sum())
        parts_out.append(mesh14.build(p, v))
        offset += len(v)
    return parts_out, {"damped": damped_total, "moved": moved_total, "raw_object_reversed": rev_total}


def optimize_base_positions(ref_parts, base_parts, iters: int = 80, lr: float = 1e-3):
    """Refine Q16 base carrier vertices (welded across UV seams) to reduce geometric simplification bias."""
    import igl
    vs_ref = [p.pos for p in ref_parts]
    fs_ref = []
    off = 0
    for p in ref_parts:
        fs_ref.append(p.faces + off)
        off += len(p.pos)
    v_ref = np.vstack(vs_ref).astype("f8")
    f_ref = np.vstack(fs_ref).astype("i4")
    scale = max(float(np.linalg.norm(v_ref.max(0) - v_ref.min(0))), 1e-8)

    out_parts = []
    for pr in base_parts:
        pos0 = pr.pos.copy().astype("f8")
        key = np.round(pos0 * 1e4).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        # Snap each unique 3D vertex directly toward closest point on ref with soft regularization
        n_uniq = int(inv.max()) + 1
        uniq_pos = np.zeros((n_uniq, 3), dtype="f8")
        cnt = np.zeros((n_uniq, 1), dtype="f8")
        np.add.at(uniq_pos, inv, pos0)
        np.add.at(cnt, inv, 1.0)
        uniq_pos /= np.maximum(cnt, 1.0)

        # Iterative projection toward closest reference surface (Gauss-Newton step + Laplacian keep-regular)
        curr = uniq_pos.copy()
        for step in range(4):
            # Query closest ref point for unique carrier verts
            sq, fi, cp = igl.point_mesh_squared_distance(curr, v_ref, f_ref)
            # Limit single step to 0.015 * scale to prevent foldover
            delta = cp - curr
            dist = np.linalg.norm(delta, axis=1, keepdims=True)
            cap = 0.008 * scale
            step_v = np.where(dist > cap, delta * (cap / np.maximum(dist, 1e-12)), delta) * 0.7
            cand = (curr + step_v)[inv]
            v_safe, _, _ = mesh14.limit_motion(pos0.astype("f4"), cand.astype("f4"), pr.faces)
            # Re-average across seam groups
            next_u = np.zeros_like(curr)
            np.add.at(next_u, inv, v_safe.astype("f8"))
            curr = next_u / np.maximum(cnt, 1.0)

        # Re-project final seam-consistent positions and quantize Q16 inside encode_base later
        final_pos = curr[inv].astype("f4")
        out_parts.append(replace(pr, pos=final_pos))
    return out_parts
