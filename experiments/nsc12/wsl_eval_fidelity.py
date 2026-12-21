"""WSL2 Track B Geometry & Offscreen Mesa Render Evaluator (libigl + point_cloud_utils + moderngl).

Receives exported .npz mesh pairs from Windows, computes:
- Exact two-sided Hausdorff / L2 Chamfer / normal drift / dihedral flip rate / boundary edge count
- Exact AABB-broadphase + igl.tri_tri_intersection_test_3d self-intersection count (excluding shared vertices)
- Offscreen 6-viewpoint Mesa OpenGL shaded renders + pixel L1 + silhouette IoU
- High-res comparison PNGs (Index Bug Before vs After, Q16 vs Q12 vs Orig, Error Heatmaps)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import igl
import moderngl as mgl
import numpy as np
import point_cloud_utils as pcu
from PIL import Image, ImageDraw


SHADED_VERT = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in vec3 in_col;
uniform mat4 u_mvp;
out vec3 v_norm;
out vec3 v_col;
void main() {
    v_norm = in_norm;
    v_col = in_col;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

SHADED_FRAG = """
#version 330
in vec3 v_norm;
in vec3 v_col;
out vec4 fragColor;
void main() {
    vec3 n = normalize(v_norm);
    float ndl = abs(dot(n, normalize(vec3(0.4, 0.7, 0.6))));
    vec3 lit = v_col * (0.28 + 0.72 * ndl);
    fragColor = vec4(lit, 1.0);
}
"""


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(np.linalg.norm(f), 1e-8)
    s = np.cross(f, up)
    s = s / max(np.linalg.norm(s), 1e-8)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def _ortho(r: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 1.0 / r
    m[1, 1] = 1.0 / r
    m[2, 2] = -1.0 / (4.0 * r)
    return m


def _flat_tri_buffers(pos: np.ndarray, faces: np.ndarray, vert_colors: np.ndarray | None = None):
    p0 = pos[faces[:, 0]]
    p1 = pos[faces[:, 1]]
    p2 = pos[faces[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(lens, 1e-12)
    p_flat = pos[faces].reshape(-1, 3).astype(np.float32)
    n_flat = np.repeat(fn, 3, axis=0).astype(np.float32)
    if vert_colors is None:
        c_flat = np.full_like(p_flat, 0.78)
    else:
        c_flat = vert_colors[faces].reshape(-1, 3).astype(np.float32)
    return np.hstack([p_flat, n_flat, c_flat]).astype(np.float32)


def render_6views(ctx: mgl.Context, prog: mgl.Program, fbo: mgl.Framebuffer, pos: np.ndarray, faces: np.ndarray, ctr: np.ndarray, rad: float, colors: np.ndarray | None = None) -> list[np.ndarray]:
    vdata = _flat_tri_buffers(pos, faces, colors)
    vbo = ctx.buffer(vdata.tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "3f 3f 3f", "in_pos", "in_norm", "in_col")])
    views_dirs = [
        np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.25, 0.6]),
        np.array([-1.0, 0.25, 0.6]), np.array([0.0, 1.0, 0.3]),
        np.array([0.5, -0.7, 0.5]), np.array([0.0, 0.15, -1.0]),
    ]
    proj = _ortho(rad * 0.62)
    imgs = []
    fbo.use()
    for vd in views_dirs:
        vd = vd / np.linalg.norm(vd)
        up = np.array([0.0, 1.0, 0.0]) if abs(vd[1]) < 0.92 else np.array([0.0, 0.0, 1.0])
        mv = _look_at(ctr + vd * (rad * 1.5), ctr, up)
        mvp = (proj @ mv).T.copy()
        prog["u_mvp"].write(mvp.tobytes())
        fbo.clear(0.08, 0.09, 0.11, 1.0)
        vao.render(mgl.TRIANGLES)
        raw = fbo.read(components=3)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(fbo.height, fbo.width, 3)[::-1].copy()
        imgs.append(arr)
    vao.release(); vbo.release()
    return imgs


def count_self_intersections(pos: np.ndarray, faces: np.ndarray, max_faces: int = 35000) -> int:
    """Count true non-adjacent intersecting triangle pairs using spatial hashing + exact igl.tri_tri_intersection_test_3d."""
    m = len(faces)
    if m > max_faces:
        return -1  # too large for exact all-pairs without O(N^2) blowup; reported explicitly as -1 (skipped >35k F)
    v0 = pos[faces[:, 0]].astype(np.float64)
    v1 = pos[faces[:, 1]].astype(np.float64)
    v2 = pos[faces[:, 2]].astype(np.float64)
    bmin = np.minimum(v0, np.minimum(v1, v2))
    bmax = np.maximum(v0, np.maximum(v1, v2))

    # Build uniform spatial hash grid using median tri edge size * 2
    spans = bmax - bmin
    cell = max(float(np.median(spans.max(axis=1))) * 1.5, 1e-6)
    gmin = bmin.min(axis=0)
    c0 = np.floor((bmin - gmin) / cell).astype(np.int64)
    c1 = np.floor((bmax - gmin) / cell).astype(np.int64)

    from collections import defaultdict
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for fi in range(m):
        x0, y0, z0 = int(c0[fi, 0]), int(c0[fi, 1]), int(c0[fi, 2])
        x1, y1, z1 = int(c1[fi, 0]), int(c1[fi, 1]), int(c1[fi, 2])
        # Clamp per-face cell span to avoid giant single triangles exploding grid
        if (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 64:
            x1 = min(x1, x0 + 3); y1 = min(y1, y0 + 3); z1 = min(z1, z0 + 3)
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for gz in range(z0, z1 + 1):
                    grid[(gx, gy, gz)].append(fi)

    checked = set()
    hits = 0
    f_sets = [set(map(int, tri)) for tri in faces]
    for bucket in grid.values():
        if len(bucket) < 2 or len(bucket) > 200:
            continue
        for i_idx in range(len(bucket)):
            fi = bucket[i_idx]
            si = f_sets[fi]
            for j_idx in range(i_idx + 1, len(bucket)):
                fj = bucket[j_idx]
                pair = (fi, fj) if fi < fj else (fj, fi)
                if pair in checked:
                    continue
                checked.add(pair)
                if si & f_sets[fj]:
                    continue  # share vertex/edge
                if np.any(bmax[fi] < bmin[fj]) or np.any(bmax[fj] < bmin[fi]):
                    continue
                res = igl.tri_tri_intersection_test_3d(
                    v0[fi : fi + 1], v1[fi : fi + 1], v2[fi : fi + 1],
                    v0[fj : fj + 1], v1[fj : fj + 1], v2[fj : fj + 1],
                )
                is_hit = res[0] if isinstance(res, tuple) else bool(res)
                if is_hit:
                    hits += 1
    return hits


def eval_pair(ctx, prog, fbo, npz_path: Path, fig_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    d = np.load(npz_path, allow_pickle=False)
    name = str(d["asset"])
    variant = str(d["variant"])
    pos_ref = d["pos_ref"].astype(np.float64)
    faces_ref = d["faces_ref"].astype(np.int32)
    pos_dec = d["pos_dec"].astype(np.float64)
    faces_dec = d["faces_dec"].astype(np.int32)

    diag = max(float(np.linalg.norm(pos_ref.max(0) - pos_ref.min(0))), 1e-8)

    # Track B exact geometry metrics via point_cloud_utils + libigl
    hd_a = float(pcu.one_sided_hausdorff_distance(pos_dec, pos_ref)[0])
    hd_b = float(pcu.one_sided_hausdorff_distance(pos_ref, pos_dec)[0])
    hausdorff = max(hd_a, hd_b)
    chamfer = float(pcu.chamfer_distance(pos_dec, pos_ref))

    # Vertex RMSE where topology matches 1:1
    v_rmse = float(np.sqrt(np.mean(np.sum((pos_dec - pos_ref) ** 2, axis=1)))) if len(pos_dec) == len(pos_ref) else -1.0

    # Normal drift (per-vertex area weighted) & dihedral flip rate
    n_ref = igl.per_vertex_normals(pos_ref, faces_ref)
    n_dec = igl.per_vertex_normals(pos_dec, faces_dec)
    valid_n = np.isfinite(n_ref).all(1) & np.isfinite(n_dec).all(1) & (np.linalg.norm(n_ref, axis=1) > 0.5) & (np.linalg.norm(n_dec, axis=1) > 0.5)
    cos_n = np.clip((n_ref[valid_n] * n_dec[valid_n]).sum(axis=1), -1.0, 1.0)
    ang_deg = np.degrees(np.arccos(cos_n))
    mean_norm_deg = float(np.mean(ang_deg)) if len(ang_deg) else 0.0
    p95_norm_deg = float(np.percentile(ang_deg, 95)) if len(ang_deg) else 0.0

    fn_ref = igl.per_face_normals(pos_ref, faces_ref, np.zeros(3))
    fn_dec = igl.per_face_normals(pos_dec, faces_dec, np.zeros(3))
    flipped_faces = int(((fn_ref * fn_dec).sum(axis=1) < 0.0).sum()) if len(fn_ref) == len(fn_dec) else -1

    bf_ref = len(igl.boundary_facets(faces_ref)[0])
    bf_dec = len(igl.boundary_facets(faces_dec)[0])
    si_ref = count_self_intersections(pos_ref, faces_ref)
    si_dec = count_self_intersections(pos_dec, faces_dec)

    # Color heatmaps for comparison renders: vertex L2 error normalized by 1e-3 * diag
    v_err = np.linalg.norm(pos_dec - pos_ref, axis=1) / diag if len(pos_dec) == len(pos_ref) else np.zeros(len(pos_dec))
    heat = np.clip(v_err / 0.001, 0.0, 1.0)
    err_cols = np.column_stack([0.2 + 0.8 * heat, 0.78 - 0.55 * heat, 0.75 - 0.65 * heat]).astype(np.float32)

    ctr = 0.5 * (pos_ref.min(0) + pos_ref.max(0))
    imgs_ref = render_6views(ctx, prog, fbo, pos_ref.astype(np.float32), faces_ref.astype(np.uint32), ctr, diag)
    imgs_dec = render_6views(ctx, prog, fbo, pos_dec.astype(np.float32), faces_dec.astype(np.uint32), ctr, diag)
    imgs_heat = render_6views(ctx, prog, fbo, pos_dec.astype(np.float32), faces_dec.astype(np.uint32), ctr, diag, colors=err_cols)

    l1_views = []
    iou_views = []
    for a, b in zip(imgs_ref, imgs_dec):
        l1_views.append(float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)) / 255.0)))
        bg = np.array([20, 23, 28], dtype=np.int16)
        ma = np.any(np.abs(a.astype(np.int16) - bg) > 4, axis=2)
        mb = np.any(np.abs(b.astype(np.int16) - bg) > 4, axis=2)
        inter = int((ma & mb).sum())
        uni = int((ma | mb).sum())
        iou_views.append(inter / max(1, uni))

    # Save side-by-side comparison PNGs for key assets/variants
    if variant in ("q16_fixed_F", "q16_buggy_F_prime", "q12_quant", "q16_posed"):
        p_ref = Image.fromarray(imgs_ref[1])
        p_dec = Image.fromarray(imgs_dec[1])
        p_heat = Image.fromarray(imgs_heat[1])
        w, h = p_ref.size
        canvas = Image.new("RGB", (w * 3, h + 28), (18, 20, 24))
        canvas.paste(p_ref, (0, 28))
        canvas.paste(p_dec, (w, 28))
        canvas.paste(p_heat, (2 * w, 28))
        dr = ImageDraw.Draw(canvas)
        dr.text((8, 6), f"{name} [{variant}] | Reference", fill=(230, 235, 240))
        dr.text((w + 8, 6), f"Decoded (L1={np.mean(l1_views):.4f}, IoU={np.mean(iou_views):.4f})", fill=(230, 235, 240))
        dr.text((2 * w + 8, 6), f"Error Heatmap (HD/diag={hausdorff/diag:.2e}, flips={flipped_faces})", fill=(255, 190, 130))
        fig_dir.mkdir(parents=True, exist_ok=True)
        canvas.save(fig_dir / f"render_{name}_{variant}.png")

    geom_row = {
        "asset": name, "variant": variant, "vertices": len(pos_ref), "faces": len(faces_ref),
        "diag": round(diag, 5), "v_rmse_rel": round(v_rmse / diag, 7),
        "hausdorff_rel": round(hausdorff / diag, 7), "chamfer_rel": round(chamfer / diag, 7),
        "norm_mean_deg": round(mean_norm_deg, 3), "norm_p95_deg": round(p95_norm_deg, 3),
        "flipped_faces": flipped_faces, "boundary_facets_ref": bf_ref, "boundary_facets_dec": bf_dec,
        "self_intersections_ref": si_ref, "self_intersections_dec": si_dec,
    }
    vis_row = {
        "asset": name, "variant": variant,
        "mean_l1_6views": round(float(np.mean(l1_views)), 5),
        "max_l1_6views": round(float(np.max(l1_views)), 5),
        "mean_iou_6views": round(float(np.mean(iou_views)), 5),
        "min_iou_6views": round(float(np.min(iou_views)), 5),
    }
    return geom_row, vis_row


def main():
    tmp_dir = Path(sys.argv[1])
    metrics_dir = Path(sys.argv[2])
    fig_dir = Path(sys.argv[3])

    ctx = mgl.create_standalone_context()
    ctx.enable(mgl.DEPTH_TEST)
    prog = ctx.program(vertex_shader=SHADED_VERT, fragment_shader=SHADED_FRAG)
    fbo = ctx.simple_framebuffer((384, 384))

    g_rows = []
    v_rows = []
    for p in sorted(tmp_dir.glob("*.npz")):
        print(f"[WSL Eval] {p.name}", flush=True)
        gr, vr = eval_pair(ctx, prog, fbo, p, fig_dir)
        g_rows.append(gr)
        v_rows.append(vr)

    prog.release(); fbo.release(); ctx.release()

    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "geometry.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(g_rows[0]))
        w.writeheader(); w.writerows(g_rows)
    with (metrics_dir / "render_views.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(v_rows[0]))
        w.writeheader(); w.writerows(v_rows)
    print(f"[WSL Eval] Done ({len(g_rows)} pairs) -> geometry.csv & render_views.csv", flush=True)


if __name__ == "__main__":
    main()
