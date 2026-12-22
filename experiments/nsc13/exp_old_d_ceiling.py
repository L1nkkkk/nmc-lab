"""Section 6 Step 1: Measure the unquantized floating-point ceiling of NSC 10 Old-D (vertex-sampled material)."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import glb_scene as G

REPO = Path(__file__).resolve().parents[2]


def _sample_tex_float(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear sample uint8/float32 texture [H, W, C] at normalized UV (u, v) with repeat wrap."""
    H, W, C = tex.shape
    u = np.mod(uv[:, 0], 1.0) * (W - 1)
    v = np.mod(uv[:, 1], 1.0) * (H - 1)
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = (u - x0)[:, None].astype(np.float32)
    fy = (v - y0)[:, None].astype(np.float32)
    t = tex.astype(np.float32) / 255.0 if tex.dtype == np.uint8 else tex
    c00 = t[y0, x0]
    c10 = t[y0, x1]
    c01 = t[y1, x0]
    c11 = t[y1, x1]
    return (c00 * (1.0 - fx) * (1.0 - fy) + c10 * fx * (1.0 - fy) + c01 * (1.0 - fx) * fy + c11 * fx * fy).astype(np.float32)


def bake_vertex_material_to_uv(
    uv: np.ndarray,
    faces: np.ndarray,
    v_vals: np.ndarray,
    res: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize per-vertex float values back into (res, res, C) UV atlas via exact barycentric interpolation."""
    C = v_vals.shape[1]
    out = np.zeros((res, res, C), dtype=np.float32)
    mask = np.zeros((res, res), dtype=bool)

    uv_m = np.mod(uv, 1.0) * (res - 1)
    p0 = uv_m[faces[:, 0]]
    p1 = uv_m[faces[:, 1]]
    p2 = uv_m[faces[:, 2]]
    v0 = v_vals[faces[:, 0]]
    v1 = v_vals[faces[:, 1]]
    v2 = v_vals[faces[:, 2]]

    for fi in range(len(faces)):
        a, b, c = p0[fi], p1[fi], p2[fi]
        # Skip UV wrap-around giant triangles that cross seam > 0.5*res cleanly or clamp normally
        if max(abs(a[0] - b[0]), abs(a[0] - c[0]), abs(a[1] - b[1]), abs(a[1] - c[1])) > 0.45 * res:
            continue
        x0 = max(0, int(math.floor(min(a[0], b[0], c[0]))))
        x1 = min(res - 1, int(math.ceil(max(a[0], b[0], c[0]))))
        y0 = max(0, int(math.floor(min(a[1], b[1], c[1]))))
        y1 = min(res - 1, int(math.ceil(max(a[1], b[1], c[1]))))
        if x1 < x0 or y1 < y0:
            continue
        denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denom) < 1e-9:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / denom
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(inside):
            iy, ix = np.nonzero(inside)
            gx = x0 + ix
            gy = y0 + iy
            interp = (
                w0[iy, ix, None] * v0[fi][None, :]
                + w1[iy, ix, None] * v1[fi][None, :]
                + w2[iy, ix, None] * v2[fi][None, :]
            )
            out[gy, gx] = interp
            mask[gy, gx] = True
    return out, mask


def run_old_d_ceiling(run_dir: Path, hero_path: Path, resolutions=(512, 1024, 2048, 4096)) -> list[dict[str, Any]]:
    scene = G.load_glb_scene("Whirlwind-4K", hero_path)
    slot_prims = {}
    for plist in scene.primitives:
        for pr in plist:
            slot_prims.setdefault(pr.material_id, []).append(pr)

    # Preload 4K master 8ch maps cleanly
    masters = {}
    for sid in range(9):
        masters[sid] = scene.build_slot_8ch_u8(sid)

    rows = []
    for res in resolutions:
        for sid in range(9):
            mt = scene.materials[sid]
            tgt = G.downsample_8ch_target(masters[sid], res)
            prs = slot_prims[sid]
            # Use primary primitive for this slot (1:1 on Whirlwind)
            pr = prs[0]
            v_mat = _sample_tex_float(tgt, pr.uv0)
            baked, mask = bake_vertex_material_to_uv(pr.uv0, pr.faces, v_mat, res)
            cov_pct = 100.0 * float(mask.mean())
            tgt_f = tgt.astype(np.float32) / 255.0

            # Compute PSNR strictly inside valid UV coverage mask
            mse_all = float(np.mean((baked[mask] - tgt_f[mask]) ** 2)) if np.any(mask) else 1.0
            psnr_all = 10.0 * math.log10(1.0 / max(mse_all, 1e-10))
            mse_rgb = float(np.mean((baked[mask][..., :3] - tgt_f[mask][..., :3]) ** 2)) if np.any(mask) else 1.0
            psnr_rgb = 10.0 * math.log10(1.0 / max(mse_rgb, 1e-10))

            # Normal angular P95 error inside valid mask
            def _to_n3(xy):
                nx = xy[..., 0] * 2.0 - 1.0
                ny = xy[..., 1] * 2.0 - 1.0
                nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
                v3 = np.stack([nx, ny, nz], axis=-1)
                return v3 / np.maximum(np.linalg.norm(v3, axis=-1, keepdims=True), 1e-8)
            n_ref = _to_n3(tgt_f[mask][..., 4:6])
            n_bak = _to_n3(baked[mask][..., 4:6])
            ang_p95 = float(np.percentile(np.degrees(np.arccos(np.clip((n_ref * n_bak).sum(1), -1.0, 1.0))), 95)) if np.any(mask) else 90.0

            rows.append({
                "asset": "Whirlwind-4K", "res": res, "slot_id": sid, "slot_name": mt.name,
                "slot_verts": len(pr.pos), "slot_tris": len(pr.faces),
                "uv_cov_pct": round(cov_pct, 2),
                "ceil_psnr_8ch_db": round(psnr_all, 3),
                "ceil_psnr_rgb_db": round(psnr_rgb, 3),
                "ceil_norm_p95_deg": round(ang_p95, 2),
            })
        sub = [r for r in rows if r["res"] == res]
        mean_8 = sum(r["ceil_psnr_8ch_db"] for r in sub) / len(sub)
        mean_n95 = sum(r["ceil_norm_p95_deg"] for r in sub) / len(sub)
        print(f"[Old-D Float Ceiling] res={res:4d} | mean 8ch PSNR={mean_8:.2f} dB | mean norm P95={mean_n95:.2f} deg | min PSNR={min(r['ceil_psnr_8ch_db'] for r in sub):.2f} dB", flush=True)

    m_dir = run_dir / "metrics"
    m_dir.mkdir(parents=True, exist_ok=True)
    with (m_dir / "old_d_ceiling.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    run_dir = REPO / "runs/nsc13-20261222T041000Z"
    run_old_d_ceiling(run_dir, REPO / "data/nsc13/ready/Whirlwind-4K.glb")
