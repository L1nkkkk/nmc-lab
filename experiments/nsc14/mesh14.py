"""A paid, indexed carrier. No reference topology or per-new-vertex IDs at decode."""
from __future__ import annotations
import ctypes as c
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments" / k) for k in ("nsc12", "nsc13")]
import glb_scene as GS
from mesh_ops import MeshOpt


def parts(scene):
    return [p for group in scene.primitives for p in group]


def library(path=None):
    if path:
        return MeshOpt(Path(path))
    hits = [p for kind in ("build/meshoptimizer.dll", "bin/meshoptimizer.dll",
                           "bin/libmeshoptimizer.so", "build/libmeshoptimizer.so")
            for p in (ROOT / "runs").glob("nsc*/" + kind)]
    if not hits:
        raise FileNotFoundError("Provide --lib with the NSC meshoptimizer build (see README.md)")
    return MeshOpt(max(hits, key=lambda p: p.stat().st_mtime))


def simplify(p, mo, ratio, permissive=False):
    f = np.ascontiguousarray(p.faces, np.uint32)
    if ratio >= 1:
        return f
    v, uv = [np.ascontiguousarray(x, np.float32) for x in (p.pos, p.uv0)]
    weights = np.array([.25, .25], np.float32)
    out = np.empty_like(f)
    fn = mo.lib.meshopt_simplifyWithAttributes
    P, N = c.c_void_p, c.c_size_t
    fn.argtypes = [P, P, N, P, N, N, P, N, P, N, P, N, c.c_float, c.c_uint, P]
    fn.restype = N
    k = fn(out.ctypes.data, f.ctypes.data, f.size, v.ctypes.data, len(v), 12,
           uv.ctypes.data, 8, weights.ctypes.data, 2, None, 3*max(1, round(len(f)*ratio)),
           1e6, 32 if permissive else 0, None)
    if not k or k % 3:
        raise RuntimeError(f"Empty simplification of {p.name}, adjust ratio")
    return out[:k//3]


def encode_base(scene, mo, ratio, permissive=False):
    """Store Q16 pos + UV sets, joint IDs & Q12 weights. No source normal/tangent links."""
    data = {}
    for i, p in enumerate(parts(scene)):
        f = simplify(p, mo, ratio, permissive)
        ids, ix = np.unique(f.ravel(), return_inverse=True)
        f = ix.reshape(-1, 3).astype(np.uint32)
        attr = [p.pos[ids], p.uv0[ids]]
        if p.uv1 is not None:
            attr.append(p.uv1[ids])
        x = np.hstack(attr)
        lo, span = x.min(0), np.ptp(x, axis=0)
        q = np.rint((x-lo)/np.maximum(span, 1e-20)*65535).astype("<u2")
        if p.joints is not None:
            q = np.hstack((q, p.joints[ids], np.rint(p.weights[ids]*4095).astype("<u2")))
        if q.shape[1] % 2:
            q = np.pad(q, ((0, 0), (0, 1)))
        data[f"desc{i}"] = np.array([p.mesh_id, p.prim_id, p.material_id, len(ids), len(f),
                                     p.joints is not None], "<u4")
        data[f"box{i}"] = np.stack((lo, span))
        data[f"v{i}"] = np.frombuffer(mo.encode_vertices(q), np.uint8)
        data[f"f{i}"] = np.frombuffer(mo.encode_indices(f, len(ids)), np.uint8)
    return data


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)


def normals(v, f):
    xyz = v[f]
    a = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    n = np.zeros_like(v)
    for idx in f.T:
        np.add.at(n, idx, a)
    bad = (n*n).sum(1) == 0
    n[bad, 2] = 1
    return normalize(n)


def build(p, v):
    n = normals(v, p.faces)
    t = GS._compute_fallback_tangents(v, n, p.uv0, p.faces)
    return replace(p, pos=v, normals=n, tangents=t)


def weights(w):
    return w / np.maximum(w.sum(1, keepdims=True), 1e-20)


def decode_base(data, mo):
    out = []
    for i in range(sum(k.startswith("desc") for k in data)):
        m, j, slot, nv, nf, skin = map(int, data[f"desc{i}"])
        lo, span = data[f"box{i}"]
        cols = len(lo)
        raw = mo.decode_vertices(data[f"v{i}"].tobytes(), nv, (cols+1+8*skin)*2)
        q = raw.view("<u2")
        x = lo + (q[:, :cols].astype("f4") / 65535)*span
        f = mo.decode_indices(data[f"f{i}"].tobytes(), nf)
        if f.max() >= nv:
            raise ValueError("Mesh index outside vertex buffer")
        out.append(GS.PrimitiveMesh(
            m, j, f"part{i}", slot, x[:, :3].copy(), f, None, x[:, 3:5].copy(),
            x[:, 5:7].copy() if cols == 7 else None, None,
            q[:, cols:cols+4].copy() if skin else None,
            weights(q[:, cols+4:cols+8].astype("f4")) if skin else None, False))
    return out


def skin_midpoint(joints, w, edges):
    """Joint IDs, not weight component positions, identify influences."""
    j = joints[edges].reshape(-1, 8)
    a = w[edges].reshape(-1, 8)
    order = np.argsort(j, axis=1, kind="stable")
    j, a = [np.take_along_axis(y, order, axis=1) for y in (j, a)]
    for i in range(7, 0, -1):
        move = (j[:, i] == j[:, i-1]) * a[:, i]
        a[:, i-1] += move
        a[:, i] -= move
    top = np.argsort(-a, axis=1, kind="stable")[:, :4]
    return np.take_along_axis(j, top, axis=1), weights(np.take_along_axis(a, top, axis=1))


def refine(p, levels):
    """Uniform 1:4 subdivision. Keep all old vertices; lock unpaired edges to the line."""
    nv = len(p.pos)
    radius = np.zeros(nv, "f4")
    lod = np.zeros(nv, "f4")
    extent = max(float(np.linalg.norm(np.ptp(p.pos, axis=0))), 1e-8)
    center = (p.pos.max(0) + p.pos.min(0)) / 2
    for step in range(1, levels+1):
        f = p.faces
        e = np.stack((f, np.roll(f, -1, axis=1)), axis=2).reshape(-1, 2)
        edges, inv, cnt = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True)
        ab, bc, ca = (inv.reshape(-1, 3)+len(p.pos)).astype(np.uint32).T
        a, b, c0 = f.T
        ff = np.stack(((a, ab, ca), (ab, b, bc), (ca, bc, c0), (ab, bc, ca)), axis=0)
        faces = ff.transpose(2, 0, 1).reshape(-1, 3).copy()
        length = np.linalg.norm(p.pos[edges[:, 0]]-p.pos[edges[:, 1]], axis=1)
        radius = np.r_[radius, np.where(cnt == 2, .32*length, 0)].astype("f4")
        lod = np.r_[lod, np.full(len(edges), step/2, "f4")]
        def extend(x):
            return np.vstack((x, x[edges].mean(1))) if x is not None else None
        j, w = p.joints, p.weights
        if j is not None:
            jj, ww = skin_midpoint(j, w, edges)
            j, w = np.vstack((j, jj)), np.vstack((w, ww))
        p = replace(p, pos=extend(p.pos), faces=faces, uv0=extend(p.uv0),
                    uv1=extend(p.uv1), joints=j, weights=w)
    # Features must be identical for vertices shared by different LODs.
    x = (p.pos-center) / extent
    features = [x, lod[:, None], radius[:, None]/extent]
    for w in (2, 8, 32):
        features.extend([np.sin(np.pi*w*x), np.cos(np.pi*w*x)])
    return p, radius[:, None], np.hstack(features).astype("f4")


def carrier(base, mapping, levels):
    refined, rad, desc, group, uv, faces = [], [], [], [], [], []
    offset = 0
    for pr in base:
        p, scale, attr = refine(pr, levels)
        refined.append(p)
        rad.append(scale)
        desc.append(attr)
        uv.append(p.uv0)
        group.append(np.full(len(p.pos), mapping[p.material_id], np.int64))
        faces.append(p.faces.astype(np.int64)+offset)
        offset += len(p.pos)
    return refined, dict(pos=np.vstack([p.pos for p in refined]), radius=np.vstack(rad),
                         feat=np.vstack(desc), group=np.concatenate(group), uv=np.vstack(uv),
                         faces=np.vstack(faces))


def deform(refined, positions):
    offset, output = 0, []
    for p in refined:
        end = offset+len(p.pos)
        output.append(build(p, positions[offset:end].copy()))
        offset = end
    if offset != len(positions):
        raise ValueError("Invalid vertex count")
    return output


def limit_motion(rest, candidate, faces):
    """Damp risky faces in object space. No source mesh or reference pose needed."""
    def area(v):
        a, b, c = v[faces].astype("f8").transpose(1, 0, 2)
        return np.cross(b-a, c-a)
    original = area(rest)
    norm2 = (original*original).sum(1)
    delta = candidate-rest
    gain = np.ones((len(rest), 1), np.float32)
    v = candidate
    for it in range(17):
        dot = (original*area(v)).sum(1)
        risk = (norm2 > 0) & (dot < .20*norm2)
        if it == 0:
            initial = int(((norm2 > 0) & (dot <= 0)).sum())
        if not risk.any():
            break
        if it == 16:
            raise ValueError("Displacement guard failed to converge")
        k = np.unique(faces[risk])
        gain[k] *= .5 if it < 12 else 0
        v = rest+gain*delta
    return v, initial, int(((gain[:, 0] < 1) & np.any(delta != 0, axis=1)).sum())
