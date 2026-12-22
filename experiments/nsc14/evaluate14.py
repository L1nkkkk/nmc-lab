"""Surface metrics in posed world space; the GLB is used on the reference side only."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import igl
import numpy as np

import mesh14 as M
import codec14 as C
from mesh14 import GS


def triangles(posed):
    vertices, faces, n = [], [], 0
    for p in posed:
        vertices.append(p["pos"])
        faces.append(p["faces"].astype("i8")+n)
        n += len(p["pos"])
    return np.vstack(vertices).astype("f8"), np.vstack(faces)


def area_vector(mesh):
    v, f = mesh
    a, b, c = v[f].transpose(1, 0, 2)
    return np.cross(b-a, c-a)


def directional(a, b, count, diag, seed):
    rng = np.random.default_rng(seed)
    av = area_vector(a)
    weights = np.linalg.norm(av, axis=1)
    ids = rng.choice(len(weights), size=count, p=weights/weights.sum())
    u, v = rng.random((2, count))
    t = np.sqrt(u)
    w = np.stack([1-t, t*(1-v), t*v], 1)
    pts = np.einsum("ij,ijk->ik", w, a[0][a[1][ids]])
    d2, fi, _ = igl.point_mesh_squared_distance(pts, *b)
    d = np.sqrt(np.maximum(0, d2))*1e6/diag
    cos = (M.normalize(av[ids])*M.normalize(area_vector(b)[fi])).sum(1)
    degrees = np.degrees(np.arccos(cos.clip(-1, 1)))
    return dict(rms_ppm=np.sqrt(np.mean(d*d)), p95_ppm=np.percentile(d, 95),
                p99_ppm=np.percentile(d, 99), sample_max_ppm=d.max(),
                angle_mean=degrees.mean(), angle_p95=np.percentile(degrees, 95))


def writer(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def reference(run, path):
    info = json.loads((run/"run.json").read_text(encoding="utf8"))
    src = GS.load_glb_scene(path.stem, path)
    if src.file_sha256 != info["input_sha256"]:
        raise ValueError("Reference file differs from the training source")
    return src, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--lib", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--samples", type=int, default=50000)
    p.add_argument("--poses", type=float, nargs="+", default=[.25, .65])
    p.add_argument("--levels", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    a = p.parse_args()
    mo = M.library(a.lib)
    src, info = reference(a.run, a.input)
    reft = {t: triangles(GS.evaluate_posed_primitives(src, t)) for t in a.poses}
    rows = []
    for path in sorted(a.run.glob("*.n14")):
        for level in ([0] if path.stem == "full" else a.levels):
            sc, _, _, _, stats = C.decode(path, mo, a.device, level=level, textures=False)
            flat = C.decode(path, mo, a.device, level, True, False)[0] if level else sc
            for time, ref in reft.items():
                rec = triangles(GS.evaluate_posed_primitives(sc, time))
                plain = triangles(GS.evaluate_posed_primitives(flat, time)) if level else rec
                if not np.array_equal(plain[1], rec[1]):
                    raise ValueError("Topology changed when displacements were disabled")
                ra, pa = area_vector(rec), area_vector(plain)
                diag = float(np.linalg.norm(np.ptp(ref[0], axis=0)))
                eps = diag*diag*1e-14
                dz = np.linalg.norm(ra, axis=1) <= eps
                ok = np.linalg.norm(pa, axis=1) > eps
                flip = ((ra*pa).sum(1) < 0) & ~dz & ok
                row = dict(**stats, pose=time, samples_per_direction=a.samples,
                           ref_faces=len(ref[1]), carrier_ok=info["carrier_ok"] or path.stem == "full",
                           degenerate=int(dz.sum()), new_degenerate_vs_planar=int((dz & ok).sum()),
                           reversed_vs_planar=int(flip.sum()))
                for name, first, second in (("ref_to_rec", ref, rec), ("rec_to_ref", rec, ref)):
                    metrics = directional(first, second, a.samples, diag, 719)
                    row.update({f"{name}_{k}": v for k, v in metrics.items()})
                rows.append(row)
                writer(a.run/"surface.csv", rows)
                print(path.stem, level, time, round(row["ref_to_rec_p99_ppm"], 1),
                      round(row["rec_to_ref_p99_ppm"], 1), row["reversed_vs_planar"], flush=True)


if __name__ == "__main__":
    main()
