"""Mesh fidelity pilot for static triangle meshes. See README for scope and units.
All units are input units unless fields specify ppm (1e-6 of reference diagonal) or deg.
This tool produces diagnostics, not a certificate of mesh validity.
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import sys
from pathlib import Path

import igl
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def load(path):
    if str(path).endswith(".npz"):
        with np.load(path, allow_pickle=False) as a:
            return a["V"], a["F"]
    return igl.read_triangle_mesh(str(path))


def validate(mesh):
    v, f = map(np.asarray, mesh)
    if v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("Expected finite positions V[N,3]")
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or len(f) == 0
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("Expected nonempty, valid integer triangle indices F[M,3]")
    return np.ascontiguousarray(v, dtype="d"), np.ascontiguousarray(f, dtype=np.int64)


def weigh_quantile(x, w, q):
    if not len(x):
        return None
    order = np.argsort(x)
    c = np.cumsum(w[order])
    return float(x[order[np.searchsorted(c, q * c[-1])]])


def angle(n, m):
    return np.rad2deg(
        np.arctan2(np.linalg.norm(np.cross(n, m), axis=1), np.einsum("ij,ij->i", n, m))
    )


def edge_data(f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges, idx, count = np.unique(
        np.sort(e, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    idx = np.ravel(idx)
    signs = np.bincount(idx, weights=np.where(e[:, 0] < e[:, 1], 1, -1))
    return edges, count, (count == 2) & (np.abs(signs) > 0)


def geom(v, f, eps, check):
    p = v[f]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    a = np.linalg.norm(cross, axis=1)
    ok = a > eps
    if not np.any(ok):
        raise ValueError("No regular triangle remains. Treat the asset as failed.")
    n = np.zeros_like(cross)
    n[ok] = cross[ok] / a[ok, None]
    valid = f[ok]
    ids = np.flatnonzero(ok)
    used = np.unique(f)
    edges, count, conflict = edge_data(f)
    ce = edges[count == 1]
    graph = coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))
    ).tocsr()
    parts = connected_components(graph, directed=False, return_labels=False) - (len(v) - len(used))
    bowties = np.flatnonzero(~igl.is_vertex_manifold(f))
    bowties = np.intersect1d(bowties, used)
    repeats = len(f) - len(np.unique(np.sort(f, axis=1), axis=0))
    hits = None
    if check:
        from igl.copyleft.cgal import remesh_self_intersections

        r = remesh_self_intersections(v, valid, detect_only=True, first_only=False)[2]
        hits = {tuple(sorted((int(ids[i]), int(ids[j])))) for i, j in r}
    # Structural counts use all original indices. Surface evaluation omits degenerate faces.
    diag = {
        "vertices": len(v),
        "used_vertices": len(used),
        "unused_vertices": len(v) - len(used),
        "triangles": len(f),
        "total_area": float(a[ok].sum() / 2),
        "degenerate": int((~ok).sum()),
        "duplicate_index_faces": int(repeats),
        "edges": len(edges),
        "vertex_connected_components": int(parts),
        "euler_index": int(len(used) - len(edges) + len(f)),
        "nonmanifold_edges": int((count > 2).sum()),
        "disconnected_vertex_fans": len(bowties),
        "boundary_edges": len(ce),
        "boundary_length": float(np.linalg.norm(v[ce[:, 0]] - v[ce[:, 1]], axis=1).sum()),
        "winding_conflict_edges": int(conflict.sum()),
        "intersection_pairs": None if hits is None else len(hits),
        "degenerate_examples": ids_of(~ok),
        "intersection_examples": None if hits is None else sorted(hits)[:10],
    }
    tree = igl.AABB()
    tree.init(v, valid)
    return {
        "v": v,
        "f": f,
        "n": n,
        "a": a,
        "ok": ok,
        "used": used,
        "diag": diag,
        "hits": hits,
        "valid": valid,
        "ids": ids,
        "tree": tree,
    }


def ids_of(mask):
    return np.flatnonzero(mask)[:10].tolist()


def matched(a, b, D):
    """Identity vertex correspondence. Face permutation and cyclic rotations allowed."""
    x, y = a["f"], b["f"]
    if a["v"].shape != b["v"].shape or x.shape != y.shape:
        return {"matched": False}

    def sortrows(f):
        return np.lexsort(np.sort(f, axis=1).T[::-1])

    perm = np.empty(len(x), dtype=int)
    perm[sortrows(x)] = sortrows(y)
    if not np.array_equal(np.sort(x, axis=1), np.sort(y[perm], axis=1)):
        return {"matched": False}

    def rotate(f):
        return np.take_along_axis(f, (np.argmin(f, axis=1)[:, None] + np.arange(3)) % 3, axis=1)

    reverse = (rotate(x) != rotate(y[perm])).any(axis=1)
    displacement = b["v"] - a["v"]
    d = np.linalg.norm(displacement, axis=1)
    k = a["ok"]
    alive = b["ok"][perm]
    both = k & alive
    e = displacement[x[k]]
    sq = (np.sum(e**2, axis=(1, 2)) + np.sum(e.sum(axis=1) ** 2, axis=1)) / 12
    rms = np.sqrt(np.average(sq, weights=a["a"][k]))
    p = a["v"][x[k]]
    longest = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2).max(axis=1)
    h = a["a"][k] / longest
    risk = 2 * d[x[k]].max(axis=1) / h
    valid_ids = np.flatnonzero(both)
    nh = angle(a["n"][both], b["n"][perm[both]])
    w = a["a"][both]
    vi = a["used"]
    mx = int(vi[np.argmax(d[vi])])
    new = None
    if a["hits"] is not None:
        inv = np.argsort(perm)
        new = {tuple(sorted((int(inv[i]), int(inv[j])))) for i, j in b["hits"]} - a["hits"]
    return {
        "matched": True,
        "ambiguous_duplicate_faces": bool(a["diag"]["duplicate_index_faces"]),
        "index_winding_reversals": int(reverse.sum()),
        "index_winding_examples": ids_of(reverse),
        "vertices_exact_all": bool(np.array_equal(a["v"], b["v"])),
        "max_displacement_used": float(d[mx]),
        "max_displacement_all": float(d.max()),
        "max_vertex_id": mx,
        "max_displacement_ppm": float(d[mx] / D * 1e6),
        "regular_surface_upper_ppm": float(d[mx] / D * 1e6) if np.array_equal(k, alive) else None,
        "vertex_rms_ppm": float(np.sqrt(np.mean(d[vi] ** 2)) / D * 1e6),
        "area_correspondence_rms_ppm": float(rms / D * 1e6),
        "normal_p99_area_deg": weigh_quantile(nh, w, 0.99),
        "normal_max_deg": float(nh.max()) if len(nh) else None,
        "normal_ge90_count": int((nh >= 90).sum()),
        "normal_ge90_examples": valid_ids[nh >= 90][:10].tolist(),
        "normal_ge90_ref_area_fraction": float(w[nh >= 90].sum() / a["a"][k].sum()),
        "new_degenerates": int((k & ~alive).sum()),
        "new_degenerate_examples": ids_of(k & ~alive),
        "new_degenerate_ref_area_fraction": float(a["a"][k & ~alive].sum() / a["a"][k].sum()),
        "margin_unproved_faces": int((risk >= 1).sum()),
        "margin_unproved_examples": np.flatnonzero(k)[risk >= 1][:10].tolist(),
        "new_intersection_pairs": None if new is None else len(new),
        "new_intersection_examples": None if new is None else sorted(new)[:10],
    }


def distance(dst, p):
    sq, t, c = dst["tree"].squared_distance(
        dst["v"], dst["valid"], np.ascontiguousarray(p, dtype="d")
    )
    return np.sqrt(np.maximum(0, sq)), dst["ids"][t], c


def directed(a, b, D, samples, seed, thresholds):
    rng = np.random.default_rng(seed)
    area = a["a"][a["ok"]]
    ids = rng.choice(a["ids"], size=samples, p=area / area.sum())
    r, s = rng.random((2, samples))
    r = np.sqrt(r)
    points = np.einsum("ij,ijk->ik", np.stack([1 - r, r * (1 - s), r * s], 1), a["v"][a["f"][ids]])
    d, t, c = distance(b, points)
    ang = angle(a["n"][ids], b["n"][t])
    ppm = d * (1e6 / D)
    probes = np.concatenate([a["v"][np.unique(a["valid"])], a["v"][a["valid"]].mean(axis=1)])
    dp, tp, cp = distance(b, probes)
    if dp.max() > d.max():
        i = dp.argmax()
        witness = [probes[i].tolist(), cp[i].tolist()]
        fid = int(tp[i])
    else:
        i = d.argmax()
        witness = [points[i].tolist(), c[i].tolist()]
        fid = int(t[i])
    # Probes are a separate diagnostic. They never enter area statistics.
    return {
        "mean_ppm": float(ppm.mean()),
        "rms_ppm": float(np.sqrt(np.mean(ppm**2))),
        "p95_ppm": float(np.percentile(ppm, 95)),
        "p99_ppm": float(np.percentile(ppm, 99)),
        "area_sample_max_ppm": float(ppm.max()),
        "probe_and_sample_max_ppm": float(max(dp.max(), d.max()) * 1e6 / D),
        "witness_xyz": witness,
        "witness_target_face": fid,
        "normal_p99_deg": float(np.percentile(ang, 99)),
        "normal_ge90_sample_fraction": float(np.mean(ang >= 90)),
        "coverage": [float(np.mean(ppm <= v)) for v in thresholds],
    }


def evaluate(
    ref,
    test,
    *,
    track="surface",
    samples=100000,
    seed=17,
    thresholds=(100, 500, 1000),
    intersections=True,
    seams=None,
):
    if (
        samples <= 0
        or track not in ("fixed", "surface")
        or not thresholds
        or not all(0 < x < np.inf for x in thresholds)
    ):
        raise ValueError("Check track, samples or thresholds")
    v, f = validate(ref)
    w, g = validate(test)
    D = float(np.linalg.norm(np.ptp(v[np.unique(f)], axis=0)))
    if not 0 < D < np.inf:
        raise ValueError("Invalid reference diagonal")
    eps = 1e-14 * D * D
    a, b = geom(v, f, eps, intersections), geom(w, g, eps, intersections)
    qa = matched(a, b, D) if track == "fixed" else None
    if seams is not None:
        if qa is None or not qa.get("matched"):
            raise ValueError("Seam pairs require corresponding vertices")
        pairs = np.atleast_2d(np.asarray(seams, dtype=np.int64))
        if pairs.shape[1] != 2 or pairs.min() < 0 or pairs.max() >= len(v):
            raise ValueError("Invalid seam indices")
        s, t = pairs.T
        base = np.linalg.norm(v[s] - v[t], axis=1)
        candidate = np.linalg.norm(w[s] - w[t], axis=1)
        qa.update(
            seam_pairs=len(s),
            max_ref_gap_ppm=float(base.max() / D * 1e6),
            max_candidate_gap_ppm=float(candidate.max() / D * 1e6),
            max_gap_growth_ppm=float(max(0, (candidate - base).max()) / D * 1e6),
        )
    ab = directed(a, b, D, samples, seed, thresholds)
    ba = directed(b, a, D, samples, seed + 1, thresholds)
    measures = []
    for tau, r, p in zip(thresholds, ab["coverage"], ba["coverage"]):
        measures.append(
            {
                "threshold_ppm": tau,
                "precision": p,
                "recall": r,
                "f_score": (2 * p * r / (p + r) if p + r else 0.0),
            }
        )
    hd = max(ab["probe_and_sample_max_ppm"], ba["probe_and_sample_max_ppm"])
    return {
        "scope": "Static geometry diagnostic only. No HD certificate, texture, renderer, or latency test.",
        "track": track,
        "samples_per_direction": samples,
        "seed": seed,
        "reference_diagonal": D,
        "double_area_epsilon": eps,
        "reference": a["diag"],
        "decoded": b["diag"],
        "correspondence": qa,
        "ref_to_dec": ab,
        "dec_to_ref": ba,
        "thresholds": measures,
        "worst_direction_p99_ppm": max(ab["p99_ppm"], ba["p99_ppm"]),
        "sampled_max_lower_estimate_ppm": hd,
        "symmetric_area_rms_ppm": float(np.hypot(ab["rms_ppm"], ba["rms_ppm"]) / np.sqrt(2)),
        "versions": {s: md.version(s) for s in ("numpy", "scipy", "libigl")},
    }


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("reference", type=Path)
    pa.add_argument("decoded", type=Path)
    pa.add_argument("--samples", type=int, default=100000)
    pa.add_argument("--seed", type=int, default=17)
    pa.add_argument("--track", choices=["fixed", "surface"], required=True)
    pa.add_argument("--threshold-ppm", type=float, nargs="+", default=[100, 500, 1000])
    pa.add_argument("--skip-intersections", action="store_true")
    pa.add_argument("--seams", type=Path, help="CSV of zero-based vertex index pairs, no header")
    pa.add_argument("--out", type=Path)
    opts = pa.parse_args()
    seams = np.loadtxt(opts.seams, dtype="i8", delimiter=",", ndmin=2) if opts.seams else None
    r = evaluate(
        load(opts.reference),
        load(opts.decoded),
        track=opts.track,
        samples=opts.samples,
        seed=opts.seed,
        thresholds=opts.threshold_ppm,
        intersections=not opts.skip_intersections,
        seams=seams,
    )
    r["sha256"] = [
        hashlib.sha256(p.read_bytes()).hexdigest() for p in (opts.reference, opts.decoded)
    ]
    text = json.dumps(r, ensure_ascii=False, indent=2, allow_nan=False)
    if opts.out:
        opts.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if opts.track == "fixed" and not r["correspondence"]["matched"]:
        sys.exit(
            "Fixed track requires matching vertex IDs and connectivity. Results are diagnostic only."
        )


if __name__ == "__main__":
    main()
