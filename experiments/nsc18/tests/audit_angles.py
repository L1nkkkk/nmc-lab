"""Standalone diagnostic for WarriorGirl/B1. Does not update any gate or run."""

import sys, argparse, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common18 import A, M, E, GS, check_source, sha, pose, require, HERE, read
import igl
import numpy as np


def audit(source, target, n):
    # Mirror the sampling in nsc14/evaluate14.directional with the same RNG.
    rng = np.random.default_rng(719)
    av = E.area_vector(source)
    weights = np.linalg.norm(av, axis=1)
    ids = rng.choice(len(weights), size=n, p=weights / weights.sum())
    u, v = rng.random((2, n))
    t = np.sqrt(u)
    w = np.stack([1 - t, t * (1 - v), t * v], 1)
    pts = np.einsum("ij,ijk->ik", w, source[0][source[1][ids]])
    _, nearest, _ = igl.point_mesh_squared_distance(pts, *target)
    na = M.normalize(av[ids])
    nb = M.normalize(E.area_vector(target))

    def angle(index):
        return np.degrees(np.arccos(np.clip((na * nb[index]).sum(axis=1), -1, 1)))

    d = angle(nearest)
    hit = d > 170.0
    actual = target[0][target[1][nearest[hit]]]
    paired = target[0][target[1][ids[hit]]]
    reversed_copy = np.logical_or.reduce(
        [np.all(actual == np.roll(paired[:, ::-1], k, axis=1), axis=(1, 2)) for k in range(3)]
    )
    return dict(
        n=n,
        nearest_deg=float(d.mean()),
        paired_deg=float(angle(ids).mean()),
        above_170=int(hit.sum()),
        exact_reversed_duplicate=int(reversed_copy.sum()),
    )


def main():
    parser = argparse.ArgumentParser()
    for name in ("ready", "lib", "full"):
        parser.add_argument("--" + name, type=Path, required=True)
    p = parser.parse_args()
    scene = GS.load_glb_scene("WarriorGirl", check_source(p.ready, "WarriorGirl"))
    decoded = A.decode(p.full, M.library(p.lib))[0]
    cfg = read(HERE / "profile.json")
    out = None
    for t in cfg["pose_times"]:
        a, b = pose(scene, t), pose(decoded, t)
        require(len(a[1]) == len(b[1]) == 77341, "full B1 only")
        # Full quantization can cyclically rotate triangle corners. Check
        # per-face correspondence instead of assuming identical index arrays.
        x, y = a[0][a[1]], b[0][b[1]]
        err = np.minimum.reduce([np.linalg.norm(x - np.roll(y, k, axis=1), axis=-1).max(1) for k in range(3)])
        ppm = float(err.max() * 1e6 / np.linalg.norm(np.ptp(a[0], axis=0)))
        require(ppm < 10, "index correspondence not established")
        for direction, src, dst in [("fwd", a, b), ("rev", b, a)]:
            row = dict(
                t=t,
                direction=direction,
                full_sha=sha(p.full),
                max_corner_ppm=ppm,
                **audit(src, dst, cfg["samples"]),
            )
            if out is None:
                out = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                out.writeheader()
            out.writerow(row)


if __name__ == "__main__":
    main()
