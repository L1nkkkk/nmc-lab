"""Deterministic visibility diagnostic. Orthographic, geometry only, one pixel-center sample."""

import argparse
import csv
from pathlib import Path

import numpy as np
from mesh_eval import load, validate
from pilot import bunny, controls
from scipy.ndimage import binary_erosion, distance_transform_edt


def cameras(n):
    # Equal bands on a sphere, looking at the referenced AABB center.
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        a = i * np.pi * (3 - np.sqrt(5))
        r = np.sqrt(1 - z * z)
        yield np.array([r * np.cos(a), r * np.sin(a), z])


def raster(mesh, eye, center, span, size, cull=True):
    v, f = mesh
    ez = eye / np.linalg.norm(eye)
    ex = np.cross([0, 0, 1] if abs(ez[2]) < 0.99 else [0, 1, 0], ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    p = (v - center) @ np.stack((ex, ey, ez), axis=1)
    p[:, :2] = p[:, :2] * (size / span) + (size - 1) / 2
    pos = p[f]
    origin = pos[:, 0]
    u = pos[:, 1] - origin
    v2 = pos[:, 2] - origin
    det = u[:, 0] * v2[:, 1] - u[:, 1] * v2[:, 0]
    front = det > 1e-12 if cull else np.abs(det) > 1e-12
    lo = np.ceil(np.clip(pos[:, :, :2].min(axis=1) - 1e-10, 0, size)).astype(int)
    hi = np.floor(np.clip(pos[:, :, :2].max(axis=1) + 1e-10, -1, size - 1)).astype(int)
    dims = np.maximum(0, hi - lo + 1)
    count = dims[:, 0] * dims[:, 1] * front
    zbuf = np.full(size * size, -np.inf)
    # Bound work arrays, including on coarse triangles covering many pixels.
    work = np.cumsum(count)
    offset = 0
    while offset < len(f):
        start = work[offset] - count[offset]
        stop = max(offset + 1, np.searchsorted(work, start + 800000, side="right"))
        ids = np.repeat(np.arange(offset, stop), count[offset:stop])
        k = np.arange(len(ids)) - (work[ids] - count[ids] - start)
        x = lo[ids, 0] + k % dims[ids, 0]
        y = lo[ids, 1] + k // dims[ids, 0]
        dx = x - origin[ids, 0]
        dy = y - origin[ids, 1]
        b = (dx * v2[ids, 1] - dy * v2[ids, 0]) / det[ids]
        c = (dy * u[ids, 0] - dx * u[ids, 1]) / det[ids]
        valid = (b >= -1e-12) & (c >= -1e-12) & (b + c <= 1 + 1e-12)
        z = origin[ids, 2] + b * u[ids, 2] + c * v2[ids, 2]
        np.maximum.at(zbuf, (y * size + x)[valid], z[valid])
        offset = stop
    return zbuf.reshape(size, size)


def measure(za, zb, D):
    a = np.isfinite(za)
    b = np.isfinite(zb)
    common = a & b
    union = (a | b).sum()
    delta = np.abs(za[common] - zb[common]) * 1e6 / D
    ca = a ^ binary_erosion(a)
    cb = b ^ binary_erosion(b)
    tail = None
    worst = None
    if ca.any() and cb.any():
        r = distance_transform_edt(~cb)[ca]
        t = distance_transform_edt(~ca)[cb]
        tail = max(np.percentile(r, 95), np.percentile(t, 95))
        worst = max(r.max(), t.max())
    return {
        "ref_pixels": int(a.sum()),
        "dec_pixels": int(b.sum()),
        "miss_pixels": int((a & ~b).sum()),
        "extra_pixels": int((b & ~a).sum()),
        "iou": float(common.sum() / union) if union else None,
        "overlap_depth_p99_ppm": float(np.percentile(delta, 99)) if delta.size else None,
        "contour_p95_px": tail,
        "contour_max_px": worst,
    }


def compare(ref, dec, eyes, size, cull=True):
    a, b = validate(ref), validate(dec)
    used = a[0][np.unique(a[1])]
    center = (used.min(axis=0) + used.max(axis=0)) / 2
    D = np.linalg.norm(np.ptp(used, axis=0))
    if not 0 < D < np.inf or size < 1:
        raise ValueError("Degenerate reference or invalid resolution")
    for i, eye in enumerate(eyes):
        za, zb = (raster(m, eye, center, 1.05 * D, size, cull) for m in (a, b))
        yield dict(
            view=i,
            eye_x=eye[0],
            eye_y=eye[1],
            eye_z=eye[2],
            resolution=size,
            cull=cull,
            **measure(za, zb, D),
        )


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--bunny", type=Path)
    pa.add_argument("--pair", nargs=2, type=Path, help="reference and decoded files")
    pa.add_argument("--views", type=int, default=16)
    pa.add_argument("--size", type=int, default=384)
    pa.add_argument("--two-sided", action="store_true")
    pa.add_argument("--out", type=Path, default=Path("views.csv"))
    opt = pa.parse_args()
    if opt.views < 1 or opt.size < 1:
        pa.error("Expected positive --views and --size")
    rows = []

    def collect(name, ref, dec, eyes, cull):
        block = [dict(case=name, **row) for row in compare(ref, dec, eyes, opt.size, cull)]
        rows.extend(block)
        scores = [r["iou"] for r in block if r["iou"] is not None]
        print(
            name,
            "IoU mean, min",
            np.mean(scores) if scores else "-",
            min(scores, default="-"),
            flush=True,
        )

    if opt.pair:
        collect("custom", *(load(p) for p in opt.pair), cameras(opt.views), not opt.two_sided)
    else:
        for name, ref, dec, *_ in controls():
            if name in ("identity", "winding", "one_hole", "slide", "same_surface"):
                collect(name, ref, dec, [np.array([0.0, 0.0, 1.0])], not opt.two_sided)
        if opt.bunny:
            for name, ref, dec, *_ in bunny(opt.bunny):
                collect(name, ref, dec, cameras(opt.views), not opt.two_sided)
    with opt.out.open("w", newline="", encoding="utf-8") as out:
        wr = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
