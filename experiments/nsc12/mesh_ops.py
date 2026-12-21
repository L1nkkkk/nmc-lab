"""Core mesh topology, meshoptimizer bindings, quantization, and geometry fidelity checks."""

from __future__ import annotations

import ctypes as c
import platform
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


class MeshOpt:
    """Thin ctypes wrapper over compiled meshoptimizer shared library."""

    def __init__(self, lib_path: Path | None = None):
        if lib_path is None:
            if platform.system() == "Windows":
                candidates = sorted(REPO.glob("runs/nsc12-*/build/meshoptimizer.dll"))
            else:
                candidates = sorted(REPO.glob("runs/nsc-*/bin/libmeshoptimizer.so"))
            if not candidates:
                raise FileNotFoundError("Compiled meshoptimizer shared library not found.")
            lib_path = candidates[-1]
        self.path = Path(lib_path).resolve()
        self.lib = c.CDLL(str(self.path))
        S, P, I, F = c.c_size_t, c.c_void_p, c.c_int, c.c_float

        def fn(name, restype, *argtypes):
            f = getattr(self.lib, "meshopt_" + name)
            f.restype = restype
            f.argtypes = list(argtypes)
            return f

        self.ibnd = fn("encodeIndexBufferBound", S, S, S)
        self.enci = fn("encodeIndexBuffer", S, P, S, P, S)
        self.deci = fn("decodeIndexBuffer", I, P, S, S, P, S)
        self.vcache = fn("optimizeVertexCache", None, P, P, S, S)
        self.vfetch = fn("optimizeVertexFetchRemap", S, P, P, S, S)
        self.vbnd = fn("encodeVertexBufferBound", S, S, S)
        self.venc = fn("encodeVertexBufferLevel", S, P, S, P, S, S, I, I)
        self.vdec = fn("decodeVertexBuffer", I, P, S, S, P, S)
        self.spatial = fn("spatialSortRemap", None, P, P, S, S)
        self.mbnd = fn("buildMeshletsBound", S, S, S, S)
        self.mbuild = fn("buildMeshlets", S, P, P, P, P, S, P, S, S, S, S, F)

    def encode_indices(self, faces: np.ndarray, n_verts: int) -> bytes:
        f = np.ascontiguousarray(faces, dtype=np.uint32)
        cap = self.ibnd(f.size, n_verts)
        buf = c.create_string_buffer(cap)
        sz = self.enci(buf, cap, f.ctypes.data, f.size)
        if sz == 0:
            raise RuntimeError("meshopt_encodeIndexBuffer failed")
        return buf.raw[:sz]

    def decode_indices(self, data: bytes, n_faces: int) -> np.ndarray:
        f = np.empty((n_faces, 3), dtype=np.uint32)
        if n_faces and self.deci(f.ctypes.data, f.size, 4, data, len(data)) != 0:
            raise ValueError("meshopt_decodeIndexBuffer failed")
        return f

    def encode_vertices(self, data: np.ndarray, level: int = 3, version: int = 1) -> bytes:
        arr = np.ascontiguousarray(data)
        n = len(arr)
        stride = arr.strides[0]
        assert stride % 4 == 0, "meshoptimizer requires vertex_size % 4 == 0"
        cap = self.vbnd(n, stride)
        buf = c.create_string_buffer(cap)
        sz = self.venc(buf, cap, arr.ctypes.data, n, stride, level, version)
        if sz == 0:
            raise RuntimeError("meshopt_encodeVertexBufferLevel failed")
        return buf.raw[:sz]

    def decode_vertices(self, data: bytes, n_verts: int, stride: int) -> np.ndarray:
        out = np.empty((n_verts, stride), dtype=np.uint8)
        if n_verts and self.vdec(out.ctypes.data, n_verts, stride, data, len(data)) != 0:
            raise ValueError("meshopt_decodeVertexBuffer failed")
        return out

    def fetch_order(self, faces: np.ndarray, n_verts: int) -> np.ndarray:
        f = np.ascontiguousarray(faces, dtype=np.uint32)
        r = np.empty(n_verts, dtype=np.uint32)
        used = self.vfetch(r.ctypes.data, f.ctypes.data, f.size, n_verts)
        # Unused vertices get 0xFFFFFFFF in remap; stable argsort places used first in fetch order, unused at end
        order = np.argsort(r, kind="stable").astype(np.int32)
        return order

    def cache_then_fetch_order(self, faces: np.ndarray, n_verts: int) -> np.ndarray:
        f = np.ascontiguousarray(faces, dtype=np.uint32)
        f_opt = np.empty_like(f)
        self.vcache(f_opt.ctypes.data, f.ctypes.data, f.size, n_verts)
        return self.fetch_order(f_opt, n_verts)

    def spatial_order(self, pos: np.ndarray) -> np.ndarray:
        p = np.ascontiguousarray(pos[:, :3], dtype=np.float32)
        n = len(p)
        remap = np.empty(n, dtype=np.uint32)
        self.spatial(remap.ctypes.data, p.ctypes.data, n, 12)
        order = np.empty(n, dtype=np.int32)
        order[remap] = np.arange(n, dtype=np.int32)
        return order

    def build_meshlets(self, pos: np.ndarray, faces: np.ndarray, max_verts: int = 64, max_tris: int = 96):
        p = np.ascontiguousarray(pos[:, :3], dtype=np.float32)
        f = np.ascontiguousarray(faces, dtype=np.uint32)
        bnd = self.mbnd(f.size, max_verts, max_tris)
        meshlets = np.empty((bnd, 4), dtype=np.uint32)
        verts = np.empty(bnd * max_verts, dtype=np.uint32)
        tris = np.empty(bnd * max_tris * 3, dtype=np.uint8)
        count = self.mbuild(
            meshlets.ctypes.data, verts.ctypes.data, tris.ctypes.data,
            f.ctypes.data, f.size, p.ctypes.data, len(p), 12,
            max_verts, max_tris, 0.0,
        )
        out = []
        for vo, to, vc, tc in meshlets[:count]:
            vids = verts[vo : vo + vc].copy()
            ltri = tris[to : to + 3 * tc].reshape(-1, 3).copy()
            out.append((vids, ltri))
        return out


def quantize_q16(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(pos[:, :3], dtype=np.float32)
    low = v.min(0)
    step = np.maximum(np.ptp(v, axis=0), 1e-12) / 65535.0
    q = np.rint((v - low) / step).clip(0, 65535).astype("<u2")
    scale = np.concatenate([low, step]).astype("<f4")
    return q, scale


def dequantize_q16(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scale[3:] + scale[:3]


def canonical_faces(faces: np.ndarray) -> np.ndarray:
    """Cyclically rotate each triangle to start at its minimum vertex index (preserves face order & winding)."""
    f = np.asarray(faces, dtype=np.uint32)
    g = f.copy()
    for shift in (1, 2):
        r = np.roll(f, shift, axis=1)
        sel = (r[:, 0] < g[:, 0]) | ((r[:, 0] == g[:, 0]) & (r[:, 1] < g[:, 1]))
        g[sel] = r[sel]
    return np.ascontiguousarray(g)


def build_topology(n: int, faces: np.ndarray):
    adj = [[] for _ in range(n)]
    edge_tris = defaultdict(list)
    for fi, (a, b, c_v) in enumerate(faces):
        a, b, c_v = int(a), int(b), int(c_v)
        adj[a].extend((b, c_v))
        adj[b].extend((a, c_v))
        adj[c_v].extend((a, b))
        for u, v, opp in ((a, b, c_v), (b, c_v, a), (c_v, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_tris[key].append((fi, opp))
    adj = [sorted(set(nbrs)) for nbrs in adj]
    return adj, edge_tris


def deterministic_order(n: int, faces: np.ndarray, adj, edge_tris, kind: str) -> np.ndarray:
    if kind == "raw":
        return np.arange(n, dtype=np.int32)
    visited = np.zeros(n, dtype=bool)
    order: list[int] = []
    if kind == "bfs_f":
        for start in range(n):
            if visited[start]:
                continue
            q = deque([start])
            visited[start] = True
            while q:
                u = q.popleft()
                order.append(u)
                for w in adj[u]:
                    if not visited[w]:
                        visited[w] = True
                        q.append(w)
        return np.array(order, dtype=np.int32)
    if kind == "gate_f":
        tri_done = np.zeros(len(faces), dtype=bool)
        gate_q = deque()

        def mark_face(fi: int):
            tri_done[fi] = True
            a, b, c_v = map(int, faces[fi])
            for x in (a, b, c_v):
                if not visited[x]:
                    visited[x] = True
                    order.append(x)
            for u, v in ((a, b), (b, c_v), (c_v, a)):
                gate_q.append((u, v))

        for fi in range(len(faces)):
            if tri_done[fi]:
                continue
            a, b, c_v = map(int, faces[fi])
            if not (visited[a] and visited[b] and visited[c_v]):
                mark_face(fi)
                while gate_q:
                    u, v = gate_q.popleft()
                    key = (u, v) if u < v else (v, u)
                    for nfi, _opp in edge_tris[key]:
                        if not tri_done[nfi]:
                            mark_face(nfi)
        for v in range(n):
            if not visited[v]:
                visited[v] = True
                order.append(v)
        return np.array(order, dtype=np.int32)
    raise ValueError(f"Unknown order kind: {kind}")


def precompute_causal_context(n: int, faces: np.ndarray, adj, edge_tris, order: np.ndarray):
    rank = np.empty(n, dtype=np.int32)
    rank[order] = np.arange(n, dtype=np.int32)
    causal_nbrs: list[list[int]] = []
    parent = np.empty(n, dtype=np.int32)
    for t, v in enumerate(order):
        v = int(v)
        nbrs = [u for u in adj[v] if rank[u] < t]
        causal_nbrs.append(nbrs)
        parent[t] = max(nbrs, key=lambda u: rank[u]) if nbrs else (int(order[t - 1]) if t > 0 else -1)

    vert_paras: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
    for fi, (a, b, c_v) in enumerate(faces):
        a, b, c_v = int(a), int(b), int(c_v)
        for vt, e1, e2 in ((a, b, c_v), (b, c_v, a), (c_v, a, b)):
            rv = rank[vt]
            if rank[e1] < rv and rank[e2] < rv:
                key = (e1, e2) if e1 < e2 else (e2, e1)
                for nfi, opp in edge_tris[key]:
                    if nfi != fi and rank[opp] < rv:
                        vert_paras[rv].append((e1, e2, opp))
    return rank, parent, causal_nbrs, vert_paras


def compute_dependency_stats(order, rank, parent, causal_nbrs, vert_paras, mode: str, page_size: int = 256):
    n = len(order)
    levels = np.zeros(n, dtype=np.int32)
    cross_page = 0
    for t, v in enumerate(order):
        v = int(v)
        if mode == "seq_delta":
            deps = [] if t == 0 else [int(order[t - 1])]
        elif vert_paras[t]:
            tri = vert_paras[t][:1] if mode == "para" else vert_paras[t]
            deps = [idx for triple in tri for idx in triple]
        elif causal_nbrs[t]:
            deps = causal_nbrs[t]
        elif mode != "island_reset" and parent[t] >= 0:
            deps = [int(parent[t])]
        else:
            deps = []
        if deps:
            levels[v] = 1 + max(int(levels[d]) for d in deps)
            if any(int(rank[d]) // page_size != t // page_size for d in deps):
                cross_page += 1
        else:
            levels[v] = 1
    hist = np.bincount(levels)[1:]
    return {
        "levels": int(levels.max()) if n else 0,
        "roots": int((levels == 1).sum()),
        "max_width": int(hist.max()) if len(hist) else 0,
        "avg_width": round(float(n / max(len(hist), 1)), 2),
        "cross_page_vertices": int(cross_page),
        "para_cov": round(sum(1 for r in vert_paras if r) / max(n, 1), 4),
    }


def face_normals(pos: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = pos[:, :3].astype(np.float64)
    v0 = p[faces[:, 0]]
    e1 = p[faces[:, 1]] - v0
    e2 = p[faces[:, 2]] - v0
    cr = np.cross(e1, e2)
    area2 = np.linalg.norm(cr, axis=1)
    safe = np.where(area2 > 1e-30, area2, 1.0)
    nrm = cr / safe[:, None]
    nrm[area2 <= 1e-30] = 0.0
    return nrm, 0.5 * area2


def edge_manifold_stats(faces: np.ndarray) -> tuple[int, int]:
    edge_cnt = defaultdict(int)
    for a, b, c_v in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c_v)), (int(c_v), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_cnt[key] += 1
    border = sum(1 for cnt in edge_cnt.values() if cnt == 1)
    nonman = sum(1 for cnt in edge_cnt.values() if cnt > 2)
    return border, nonman


def evaluate_geometry_fidelity(ref_pos: np.ndarray, ref_faces: np.ndarray, dec_pos: np.ndarray, dec_faces: np.ndarray) -> dict:
    """Evaluate Track B geometry error relative to float32 source positions."""
    diag = float(np.linalg.norm(np.ptp(ref_pos[:, :3], axis=0)))
    diag = max(diag, 1e-12)
    err_ppm = np.linalg.norm(ref_pos[:, :3] - dec_pos[:, :3], axis=1) * 1e6 / diag
    ref_n, ref_a = face_normals(ref_pos, ref_faces)
    dec_n, dec_a = face_normals(dec_pos, dec_faces)
    dots = np.sum(ref_n * dec_n, axis=1).clip(-1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    ok = ref_a > 0
    # Cracks check across vertices that were originally coincident
    _, first, inv = np.unique(ref_pos[:, :3], axis=0, return_index=True, return_inverse=True)
    cracks = np.linalg.norm(dec_pos[:, :3] - dec_pos[first[inv.ravel()], :3], axis=1)
    border, nonman = edge_manifold_stats(dec_faces)
    src_border, src_nonman = edge_manifold_stats(ref_faces)
    return {
        "rms_ppm": float(np.sqrt(np.mean(err_ppm**2))),
        "p95_ppm": float(np.percentile(err_ppm, 95)),
        "p99_ppm": float(np.percentile(err_ppm, 99)),
        "max_ppm": float(err_ppm.max()),
        "angle_mean_deg": float(np.average(ang, weights=np.maximum(ref_a, 1e-30))) if ref_a.sum() > 0 else 0.0,
        "angle_p95_deg": float(np.percentile(ang[ok], 95)) if ok.any() else 0.0,
        "flips": int(np.sum(ok & (ang > 90.0))),
        "new_deg": int(np.sum(ok & (dec_a <= 1e-30))),
        "splits": int((cracks > 1e-6 * diag).sum()),
        "max_gap_ppm": float(cracks.max() * 1e6 / diag),
        "border": border,
        "src_border": src_border,
        "nonman": nonman,
        "src_nonman": src_nonman,
    }
