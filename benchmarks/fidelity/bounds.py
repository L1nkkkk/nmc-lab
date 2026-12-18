"""Experimental adaptive brackets on nondegenerate triangle surfaces. Uses float64,
not certified interval arithmetic. Best suited to small controls. See README."""

import argparse
import json
from pathlib import Path

import numpy as np
from mesh_eval import distance, geom, load, validate
from pilot import controls


def patch_bounds(p, dst):
    # One closest point per corner gives lower bounds. The center selects one
    # convex target triangle for the entire patch. Map corners to any three
    # points in this triangle to obtain a constructive (possibly loose) upper.
    mid = p.mean(axis=1)
    d, face, q = distance(dst, mid)
    vdis, _, _ = distance(dst, p.reshape(-1, 3))
    lower = np.maximum(d, vdis.reshape(-1, 3).max(axis=1))
    a, b, c = dst["v"][dst["f"][face]].transpose(1, 0, 2)
    e1 = b - a
    e2 = c - a
    normal = np.cross(e1, e2)
    offset = p - a[:, None, :]
    denom = (normal * normal).sum(axis=1)[:, None]
    x = np.einsum("ijk,ik->ij", np.cross(offset, e2[:, None]), normal) / denom
    y = np.einsum("ijk,ik->ij", np.cross(e1[:, None], offset), normal) / denom
    # These barycentrics need only give feasible points, not closest points.
    weights = np.maximum(0, np.stack([1 - x - y, x, y], axis=-1))
    weights /= weights.sum(axis=-1, keepdims=True)
    pts = np.einsum("ijk,ikl->ijl", weights, np.stack([a, b, c], axis=1))
    upper = np.minimum(
        np.linalg.norm(pts - p, axis=-1), np.linalg.norm(p - q[:, None], axis=-1)
    ).max(axis=-1)
    if not np.isfinite(upper).all() or np.any(lower > upper + 1e-7):
        raise ArithmeticError("Unstable bound calculation")
    return lower, np.maximum(upper, lower)


def split(p):
    a, b, c = p.transpose(1, 0, 2)
    ab = (a + b) * 0.5
    bc = (b + c) * 0.5
    ca = (c + a) * 0.5
    return np.concatenate(
        [np.stack(t, axis=1) for t in [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]]
    )


def direction(a, b, tol, budget):
    # Drop a triangle only when its entire upper bound is <= current global
    # lower plus tol. Retain the largest upper on all pruned triangles.
    p = a["v"][a["valid"]]
    if len(p) > budget:
        raise ValueError("Increase triangle budget above input size")
    lo = pruned = 0.0
    count = rounds = 0
    while True:
        low, high = patch_bounds(p, b)
        lo = max(lo, float(low.max()))
        hi = max(pruned, float(high.max()))
        count += len(p)
        rounds += 1
        keep = high > lo + tol
        if not keep.any() or count + 4 * int(keep.sum()) > budget or rounds >= 40:
            break
        pruned = max(pruned, float(high[~keep].max(initial=0)))
        p = split(p[keep])
    return {
        "lower_ppm": lo * 1e6,
        "upper_ppm": hi * 1e6,
        "rounds": rounds,
        "patches": count,
        "tolerance_reached": bool(hi - lo <= tol),
    }


def bracket(ref, dec, gap_ppm=10.0, budget=300000):
    if not 0 < gap_ppm < np.inf:
        raise ValueError("Invalid gap")
    v, f = validate(ref)
    w, g = validate(dec)
    used = v[np.unique(f)]
    D = np.linalg.norm(np.ptp(used, axis=0))
    if not 0 < D < np.inf:
        raise ValueError("Invalid reference diagonal")
    o = used.min(axis=0)
    a = geom((v - o) / D, f, 1e-14, False)
    b = geom((w - o) / D, g, 1e-14, False)
    da = direction(a, b, gap_ppm * 1e-6, budget)
    db = direction(b, a, gap_ppm * 1e-6, budget)
    lo = max(da["lower_ppm"], db["lower_ppm"])
    hi = max(da["upper_ppm"], db["upper_ppm"])
    return {
        "scope": "Empirical float64 bracket; no formal rounding guarantee. Regular triangles only.",
        "gap_ppm": gap_ppm,
        "budget_per_direction": budget,
        "ref_to_dec": da,
        "dec_to_ref": db,
        "lower_ppm": lo,
        "upper_ppm": hi,
        "tolerance_reached": bool(hi - lo <= gap_ppm),
        "omitted_ref": a["diag"]["degenerate"],
        "omitted_dec": b["diag"]["degenerate"],
    }


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--pair", nargs=2, type=Path)
    pa.add_argument("--gap-ppm", type=float, default=10.0)
    pa.add_argument("--budget", type=int, default=300000)
    pa.add_argument("--out", type=Path)
    opt = pa.parse_args()
    cases = (
        [("custom", load(opt.pair[0]), load(opt.pair[1]))]
        if opt.pair
        else [
            (name, ref, dec)
            for name, ref, dec, *_ in controls()
            if name
            in (
                "identity",
                "one_hole",
                "extra_piece",
                "translate",
                "winding",
                "reconnect",
                "sliver_flip",
            )
        ]
    )
    out = {name: bracket(ref, dec, opt.gap_ppm, opt.budget) for name, ref, dec in cases}
    result = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if opt.out:
        opt.out.write_text(result, encoding="utf-8")
    else:
        print(result)
