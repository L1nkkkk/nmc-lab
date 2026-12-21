"""Full glTF/GLB asset loader (multi-node, multi-primitive, transforms, skinning) + stress generator."""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
CACHE_NSC = REPO / "data/nsc"
CACHE_NSC12 = REPO / "data/nsc12"

# Asset catalog strictly separated into dev (used for design/tuning) and unseen (held-out evaluation).
DEV_ASSETS = {
    "rock": {"split": "dev", "family": "organic_scan", "source": "PolyHaven CC0 (rock_07)"},
    "BoomBox": {"split": "dev", "family": "hard_surface", "source": "Khronos glTF-Sample-Assets"},
    "Corset": {"split": "dev", "family": "cloth_thin", "source": "Khronos glTF-Sample-Assets"},
}

UNSEEN_ASSETS = {
    "foil": {"split": "unseen", "family": "thin_sheet", "source": "NMC-Lab synthetic dual-layer"},
    "DamagedHelmet": {"split": "unseen", "family": "hard_surface", "source": "Khronos glTF-Sample-Assets"},
    "Lantern": {"split": "unseen", "family": "hard_surface_multi", "source": "Khronos glTF-Sample-Assets"},
    "WaterBottle": {"split": "unseen", "family": "hard_surface", "source": "Khronos glTF-Sample-Assets"},
    "AntiqueCamera": {"split": "unseen", "family": "mechanical_multi", "source": "Khronos glTF-Sample-Assets"},
    "Avocado": {"split": "unseen", "family": "organic_scan", "source": "Khronos glTF-Sample-Assets"},
    "DragonAttenuation": {"split": "unseen", "family": "highpoly_sculpt", "source": "Khronos glTF-Sample-Assets"},
    "ABeautifulGame": {"split": "unseen", "family": "highpoly_scene", "source": "Khronos glTF-Sample-Assets"},
    "Fox": {"split": "unseen", "family": "rigged_character", "source": "Khronos glTF-Sample-Assets"},
    "CesiumMan": {"split": "unseen", "family": "rigged_character", "source": "Khronos glTF-Sample-Assets"},
}


@dataclass
class AssetMesh:
    name: str
    split: str
    family: str
    source: str
    file_sha256: str
    file_bytes: int
    pos: np.ndarray            # (N, 3) float32 world-space positions (all nodes/primitives merged)
    faces: np.ndarray          # (M, 3) uint32 global vertex indices
    normals: np.ndarray | None # (N, 3) float32
    uv0: np.ndarray | None     # (N, 2) float32
    tangents: np.ndarray | None# (N, 4) float32
    joints: np.ndarray | None  # (N, 4) uint16
    weights: np.ndarray | None # (N, 4) float32
    prim_ids: np.ndarray       # (M,) int32 per-face primitive index
    mat_ids: np.ndarray        # (M,) int32 per-face material index
    textures_raw_bytes: int    # Total embedded image payload bytes in GLB/glTF
    node_instances: int
    primitive_count: int
    has_skin: bool
    has_negative_scale: bool


def _mat4_from_trs(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    q = np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    s = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    x, y, z, w = q
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot * s[None, :]
    m[:3, 3] = t
    return m


def _read_accessor(doc: dict, bin_blob: bytes, idx: int) -> np.ndarray:
    acc = doc["accessors"][idx]
    comp_map = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    type_cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dt = np.dtype(comp_map[acc["componentType"]])
    k = type_cnt[acc["type"]]
    count = int(acc["count"])
    if "bufferView" in acc:
        bv = doc["bufferViews"][acc["bufferView"]]
        off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride", k * dt.itemsize))
        arr = np.ndarray((count, k), dt, bin_blob, off, strides=(stride, dt.itemsize)).copy()
    else:
        arr = np.zeros((count, k), dtype=dt)
    if acc.get("normalized") and dt.kind in ("u", "i"):
        max_v = float((1 << (8 * dt.itemsize)) - 1) if dt.kind == "u" else float((1 << (8 * dt.itemsize - 1)) - 1)
        arr = np.maximum(arr.astype(np.float32) / max_v, -1.0)
    return arr


def load_gltf_or_glb(name: str, path: Path, meta: dict[str, str], bin_override: Path | None = None) -> AssetMesh:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    fbytes = len(raw)
    if path.suffix.lower() == ".glb":
        l_json = struct.unpack_from("<I", raw, 12)[0]
        doc = json.loads(raw[20 : 20 + l_json])
        bin_blob = raw[28 + l_json :]
        tex_bytes = sum(int(bv["byteLength"]) for img in doc.get("images", []) if "bufferView" in img for bv in [doc["bufferViews"][img["bufferView"]]])
    else:
        doc = json.loads(raw.decode("utf-8"))
        bin_path = bin_override or (path.parent / doc["buffers"][0]["uri"])
        bin_blob = bin_path.read_bytes()
        fbytes += len(bin_blob)
        tex_bytes = 0
        for img in doc.get("images", []):
            if "uri" in img and not img["uri"].startswith("data:"):
                ip = path.parent / img["uri"]
                if ip.exists():
                    tex_bytes += ip.stat().st_size

    # Traverse scene hierarchy to gather all mesh instances with world transforms
    nodes = doc.get("nodes", [])
    scenes = doc.get("scenes", [])
    root_nodes = scenes[doc.get("scene", 0)]["nodes"] if scenes else list(range(len(nodes)))
    instances: list[tuple[int, np.ndarray]] = []

    def walk(ni: int, parent_m: np.ndarray):
        nd = nodes[ni]
        wm = parent_m @ _mat4_from_trs(nd)
        if "mesh" in nd:
            instances.append((int(nd["mesh"]), wm))
        for ch in nd.get("children", []):
            walk(int(ch), wm)

    if nodes:
        for rn in root_nodes:
            walk(int(rn), np.eye(4, dtype=np.float64))
    else:
        for mi in range(len(doc.get("meshes", []))):
            instances.append((mi, np.eye(4, dtype=np.float64)))

    all_pos, all_faces = [], []
    all_nrm, all_uv0, all_tan, all_jnt, all_wgt = [], [], [], [], []
    all_pid, all_mid = [], []
    v_offset = 0
    prim_counter = 0
    has_neg = False
    has_skin = False
    any_nrm = any_uv0 = any_tan = any_skin = False

    # First pass to check attribute presence across all primitives
    for mi, _ in instances:
        for prim in doc["meshes"][mi]["primitives"]:
            attrs = prim["attributes"]
            any_nrm |= ("NORMAL" in attrs)
            any_uv0 |= ("TEXCOORD_0" in attrs)
            any_tan |= ("TANGENT" in attrs)
            any_skin |= ("JOINTS_0" in attrs and "WEIGHTS_0" in attrs)
    has_skin = any_skin

    for mi, wm in instances:
        det = float(np.linalg.det(wm[:3, :3]))
        neg = det < 0.0
        has_neg |= neg
        nrm_mat = np.linalg.inv(wm[:3, :3]).T if abs(det) > 1e-18 else np.eye(3)
        for prim in doc["meshes"][mi]["primitives"]:
            mode = prim.get("mode", 4)
            if mode != 4:
                continue  # skip non-triangle primitives
            attrs = prim["attributes"]
            p = _read_accessor(doc, bin_blob, attrs["POSITION"]).astype(np.float64)
            nv = len(p)
            p_world = (p @ wm[:3, :3].T + wm[:3, 3]).astype(np.float32)

            if "indices" in prim:
                idx = _read_accessor(doc, bin_blob, prim["indices"]).ravel().astype(np.uint32)
            else:
                idx = np.arange(nv, dtype=np.uint32)
            faces = idx.reshape(-1, 3).copy()
            if neg:
                faces = faces[:, [0, 2, 1]]  # preserve outward winding on negative-scale transforms
            faces += v_offset

            all_pos.append(p_world)
            all_faces.append(faces)
            all_pid.append(np.full(len(faces), prim_counter, dtype=np.int32))
            all_mid.append(np.full(len(faces), int(prim.get("material", -1)), dtype=np.int32))

            if any_nrm:
                if "NORMAL" in attrs:
                    n = _read_accessor(doc, bin_blob, attrs["NORMAL"]).astype(np.float64)
                    nw = n @ nrm_mat.T
                    nl = np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-12)
                    all_nrm.append((nw / nl).astype(np.float32))
                else:
                    all_nrm.append(np.zeros((nv, 3), dtype=np.float32))
            if any_uv0:
                if "TEXCOORD_0" in attrs:
                    all_uv0.append(_read_accessor(doc, bin_blob, attrs["TEXCOORD_0"]).astype(np.float32)[:, :2])
                else:
                    all_uv0.append(np.zeros((nv, 2), dtype=np.float32))
            if any_tan:
                if "TANGENT" in attrs:
                    t = _read_accessor(doc, bin_blob, attrs["TANGENT"]).astype(np.float32)
                    if neg:
                        t[:, 3] *= -1.0
                    all_tan.append(t)
                else:
                    all_tan.append(np.array([[1, 0, 0, 1]] * nv, dtype=np.float32))
            if any_skin:
                if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                    all_jnt.append(_read_accessor(doc, bin_blob, attrs["JOINTS_0"]).astype(np.uint16)[:, :4])
                    all_wgt.append(_read_accessor(doc, bin_blob, attrs["WEIGHTS_0"]).astype(np.float32)[:, :4])
                else:
                    all_jnt.append(np.zeros((nv, 4), dtype=np.uint16))
                    all_wgt.append(np.zeros((nv, 4), dtype=np.float32))

            v_offset += nv
            prim_counter += 1

    return AssetMesh(
        name=name,
        split=meta["split"],
        family=meta["family"],
        source=meta["source"],
        file_sha256=sha,
        file_bytes=fbytes,
        pos=np.vstack(all_pos),
        faces=np.vstack(all_faces),
        normals=np.vstack(all_nrm) if any_nrm else None,
        uv0=np.vstack(all_uv0) if any_uv0 else None,
        tangents=np.vstack(all_tan) if any_tan else None,
        joints=np.vstack(all_jnt) if any_skin else None,
        weights=np.vstack(all_wgt) if any_skin else None,
        prim_ids=np.concatenate(all_pid),
        mat_ids=np.concatenate(all_mid),
        textures_raw_bytes=tex_bytes,
        node_instances=len(instances),
        primitive_count=prim_counter,
        has_skin=has_skin,
        has_negative_scale=has_neg,
    )


def fetch_khronos_glb(name: str, cache_dir: Path = CACHE_NSC12, offline: bool = False) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"{name}.glb"
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    if offline:
        raise FileNotFoundError(f"Offline mode and missing {dst}")
    url = f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/{name}/glTF-Binary/{name}.glb"
    req = urllib.request.Request(url, headers={"User-Agent": "NMC-Lab-NSC12/1.0"})
    tmp = dst.with_suffix(".glb.tmp")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.replace(dst)
    return dst


def load_asset(name: str, offline: bool = False) -> AssetMesh:
    if name == "rock":
        return load_gltf_or_glb(
            "rock",
            CACHE_NSC / "rock_07/rock_07.gltf",
            DEV_ASSETS["rock"],
            bin_override=CACHE_NSC / "rock_07/rock_07.bin",
        )
    if name == "foil":
        y, x = np.mgrid[0:32, 0:32]
        a = np.zeros((1024, 3), dtype=np.float32)
        a[:, 0] = (x.ravel() / 31.0 - 0.5) * 0.65
        a[:, 1] = 0.5 - y.ravel() / 31.0
        a[:, 2] = 0.009 * np.sin(9.0 * a[:, 0])
        b = a.copy()
        b[:, 2] += 0.00035
        a[0, 2] = -0.17
        b[0, 2] = 0.17
        j, i = np.mgrid[0:31, 0:31]
        idx0 = j * 32 + i
        f0 = np.stack((idx0, idx0 + 32, idx0 + 33, idx0, idx0 + 33, idx0 + 1), -1).reshape(-1, 3).astype(np.uint32)
        uv0 = ((np.c_[x.ravel(), y.ravel()] + 0.5) / 32.0).astype(np.float32)
        pos = np.vstack([a, b])
        faces = np.vstack([f0, f0 + 1024])
        uv = np.vstack([uv0, uv0])
        return AssetMesh(
            name="foil", split="unseen", family=UNSEEN_ASSETS["foil"]["family"],
            source=UNSEEN_ASSETS["foil"]["source"], file_sha256="deterministic_foil",
            file_bytes=pos.nbytes + faces.nbytes, pos=pos, faces=faces,
            normals=None, uv0=uv, tangents=None, joints=None, weights=None,
            prim_ids=np.zeros(len(faces), dtype=np.int32),
            mat_ids=np.zeros(len(faces), dtype=np.int32),
            textures_raw_bytes=0, node_instances=1, primitive_count=1,
            has_skin=False, has_negative_scale=False,
        )
    if name in ("BoomBox", "Corset"):
        meta = DEV_ASSETS[name]
        return load_gltf_or_glb(name, CACHE_NSC / f"{name}.glb", meta)
    if name in UNSEEN_ASSETS:
        glb_path = fetch_khronos_glb(name, CACHE_NSC12, offline=offline)
        return load_gltf_or_glb(name, glb_path, UNSEEN_ASSETS[name])
    raise KeyError(f"Unknown asset: {name}")


def generate_stress_suite() -> list[AssetMesh]:
    """Generate controlled edge-case stress meshes (never mixed into production averages)."""
    rng = np.random.default_rng(1201)
    suite: list[AssetMesh] = []

    def wrap(name: str, pos: np.ndarray, faces: np.ndarray, nrm=None, uv=None) -> AssetMesh:
        return AssetMesh(
            name=name, split="stress", family="synthetic_stress", source="synthetic",
            file_sha256="synthetic", file_bytes=pos.nbytes + faces.nbytes,
            pos=np.ascontiguousarray(pos, dtype=np.float32),
            faces=np.ascontiguousarray(faces, dtype=np.uint32),
            normals=nrm, uv0=uv, tangents=None, joints=None, weights=None,
            prim_ids=np.zeros(len(faces), dtype=np.int32),
            mat_ids=np.zeros(len(faces), dtype=np.int32),
            textures_raw_bytes=0, node_instances=1, primitive_count=1,
            has_skin=False, has_negative_scale=False,
        )

    # 1. Dual thin sheet (2 parallel sheets separated by 1e-4)
    gx, gy = np.meshgrid(np.linspace(-1, 1, 12), np.linspace(-1, 1, 12))
    p_top = np.column_stack([gx.ravel(), gy.ravel(), np.full(144, 5e-5)])
    p_bot = np.column_stack([gx.ravel(), gy.ravel(), np.full(144, -5e-5)])
    f_grid = []
    for r in range(11):
        for c in range(11):
            a = r * 12 + c
            f_grid.extend([[a, a + 12, a + 13], [a, a + 13, a + 1]])
    f_top = np.array(f_grid, dtype=np.uint32)
    f_bot = f_top[:, [0, 2, 1]] + 144
    suite.append(wrap("stress_thin_double_sheet", np.vstack([p_top, p_bot]), np.vstack([f_top, f_bot])))

    # 2. Coincident positions with distinct normals/UVs (hard-edge cube split into 24 vertices)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float32)
    quads = [(0,1,3,2), (4,6,7,5), (0,4,5,1), (2,3,7,6), (0,2,6,4), (1,5,7,3)]
    c_pos, c_nrm, c_uv, c_faces = [], [], [], []
    nrms = [(0,0,-1),(0,0,1),(0,-1,0),(0,1,0),(-1,0,0),(1,0,0)]
    for qi, qd in enumerate(quads):
        base = len(c_pos)
        for ci, uv in zip(qd, ((0,0),(1,0),(1,1),(0,1))):
            c_pos.append(corners[ci]); c_nrm.append(nrms[qi]); c_uv.append(uv)
        c_faces.extend([[base, base+1, base+2], [base, base+2, base+3]])
    suite.append(wrap("stress_coincident_attrs", np.array(c_pos, "f"), np.array(c_faces, "u4"),
                      nrm=np.array(c_nrm, "f"), uv=np.array(c_uv, "f")))

    # 3. Near-coincident (1e-5 spacing)
    p_near = p_top.copy()
    p_near2 = p_top.copy() + np.array([1e-5, 0.0, 1e-5])
    suite.append(wrap("stress_near_coincident", np.vstack([p_near, p_near2]), np.vstack([f_top, f_top + 144])))

    # 4. Duplicate triangles
    suite.append(wrap("stress_dup_tris", p_top, np.vstack([f_top, f_top[:10]])))

    # 5. Isolated unreferenced vertices
    p_iso = np.vstack([p_top, rng.uniform(-1, 1, (19, 3)).astype(np.float32)])
    suite.append(wrap("stress_isolated_verts", p_iso, f_top))

    # 6. Multiple disconnected islands (7 separate patches)
    isl_p, isl_f = [], []
    for k in range(7):
        off = len(isl_p) * 16
        g2x, g2y = np.meshgrid(np.linspace(0, 0.3, 4), np.linspace(0, 0.3, 4))
        isl_p.append(np.column_stack([g2x.ravel() + k * 0.5, g2y.ravel(), np.sin(g2x.ravel() * 4 + k)]))
        ff = [[r*4+c, (r+1)*4+c, (r+1)*4+c+1] for r in range(3) for c in range(3)]
        ff += [[r*4+c, (r+1)*4+c+1, r*4+c+1] for r in range(3) for c in range(3)]
        isl_f.append(np.array(ff, dtype=np.uint32) + off)
    suite.append(wrap("stress_multi_island", np.vstack(isl_p), np.vstack(isl_f)))

    # 7. Long strip mesh (2x100 grid)
    lx, ly = np.meshgrid(np.linspace(0, 20, 100), np.linspace(0, 0.2, 2))
    lp = np.column_stack([lx.ravel(), ly.ravel(), 0.05 * np.sin(lx.ravel())])
    lf = []
    for c in range(99):
        lf.extend([[c, c + 100, c + 101], [c, c + 101, c + 1]])
    suite.append(wrap("stress_long_strip", lp, np.array(lf, dtype=np.uint32)))

    # 8. Extreme quantization range (1e6 : 1e-3 aspect)
    ep = p_top.copy()
    ep[:, 0] *= 1e4
    ep[:, 2] *= 1e-3
    suite.append(wrap("stress_extreme_range", ep, f_top))

    # 9. Constant Z axis + tail < 16 (67 vertices = 64 + 3)
    cx, cy = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    cp = np.vstack([np.column_stack([cx.ravel(), cy.ravel(), np.full(64, 0.42)]), np.array([[1.2, 0.0, 0.42], [1.2, 0.3, 0.42], [1.4, 0.15, 0.42]])])
    cf = [[r*8+c, (r+1)*8+c, (r+1)*8+c+1] for r in range(7) for c in range(7)]
    cf += [[r*8+c, (r+1)*8+c+1, r*8+c+1] for r in range(7) for c in range(7)]
    cf.append([64, 65, 66])
    suite.append(wrap("stress_const_axis_tail3", cp, np.array(cf, dtype=np.uint32)))

    # 10. Non-manifold edge (3 triangles sharing edge 0-1)
    nmp = np.array([[0,0,0],[1,0,0],[0.5,1,0],[0.5,-1,0],[0.5,0,1]], dtype=np.float32)
    nmf = np.array([[0,1,2],[0,1,3],[0,1,4]], dtype=np.uint32)
    suite.append(wrap("stress_nonmanifold_edge", nmp, nmf))

    # 11. Pre-existing self-intersection (two crossing triangles)
    sip = np.array([[0,0,0],[2,0,0],[1,2,0],[1,-0.5,-1],[1,1.5,1],[1,1.5,-1]], dtype=np.float32)
    sif = np.array([[0,1,2],[3,4,5]], dtype=np.uint32)
    suite.append(wrap("stress_self_intersecting", sip, sif))

    return suite
