"""Run the benchmark controls, and optionally a quantization sweep on Stanford Bunny."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import qpos
from mesh_eval import evaluate, load


def grid(n=1):
    a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    v = np.c_[a.ravel(), b.ravel(), np.zeros(a.size)] / n
    i = np.arange(len(v)).reshape(a.shape)[:-1, :-1].ravel()
    f = np.vstack([np.c_[i, i + 1, i + n + 2], np.c_[i, i + n + 2, i + n + 1]])
    return v, f


def controls():
    v, f = grid()
    yield "identity", (v, f), (v.copy(), f.copy()), "fixed", None
    yield "face_order", (v, f), (v, np.roll(f[::-1], 1, axis=1)), "fixed", None
    yield "same_surface", (v, f), grid(13), "surface", None
    yield "winding", (v, f), (v, np.array([[0, 3, 1], [0, 3, 2]])), "fixed", None
    w = v.copy()
    w[:, 2] += 1e-3
    yield "translate", (v, f), (w, f), "fixed", None
    w = v.copy()
    w[3, 2] = 0.3
    yield "reconnect", (w, f), (w, np.array([[0, 1, 2], [1, 3, 2]])), "surface", None
    # Thin triangle with a height of only 0.0001 input units.
    a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0001, 0.0]])
    tri = np.array([[0, 1, 2]])
    b = a.copy()
    b[2, 1] *= -1
    yield "sliver_flip", (a, tri), (b, tri), "fixed", None
    b = b.copy()
    b[2, 1] = 0.0
    v2 = np.vstack((a, v + [0, 0, 0.5]))
    w2 = np.vstack((b, v + [0, 0, 0.5]))
    g2 = np.vstack((tri, f + 3))
    yield "collapse", (v2, g2), (w2, g2), "fixed", None
    top = np.array([[0.15, 0.1, 1e-4], [0.85, 0.25, 1e-4], [0.35, 0.8, 1e-4]])
    v2 = np.vstack((v, top))
    g2 = np.vstack((f, tri + 4))
    w2 = v2.copy()
    w2[-1, 2] = -1e-4
    yield "crossing", (v2, g2), (w2, g2), "fixed", None
    small = top.copy()
    small[:, :2] *= 0.005
    small[:, 2] = 0.1
    yield "extra_piece", (v, f), (np.vstack((v, small)), np.vstack((f, tri + 4))), "surface", None
    v2 = v[f].reshape(-1, 3)
    f2 = np.arange(6).reshape(2, 3)
    w2 = v2.copy()
    w2[3:, 2] += 2e-4
    yield "split_seam", (v2, f2), (w2, f2), "fixed", [(0, 3), (2, 4)]
    v, f = grid(20)
    yield "one_hole", (v, f), (v, np.delete(f, 210, axis=0)), "surface", None
    # Tangential displacement can move the mapped attribute field with no surface error.
    v, f = grid(2)
    w = v.copy()
    w[4, 0] += 0.2
    yield "slide", (v, f), (w, f), "fixed", None


def bunny(path):
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "b1acc63bece78444aa2e15bdcc72371a201279b98c6f5d4b74c993d02f0566fe"
    ):
        raise ValueError("Expected original Stanford bun_zipper.ply")
    v, f = load(path)
    yield "bunny_original", (v, f), (v, f), "fixed", None
    for bits in (8, 10, 12, 14, 16):
        stream = qpos.encode(v, f, bits)
        yield f"bunny_Q{bits:02}", (v, f), (qpos.decode(stream), f), "fixed", None


def row(name, seed, r):
    f = r["correspondence"] or {}
    return dict(
        case=name,
        seed=seed,
        track=r["track"],
        n=r["samples_per_direction"],
        p99_ppm=r["worst_direction_p99_ppm"],
        rms_ppm=r["symmetric_area_rms_ppm"],
        sampled_probes_max_ppm=r["sampled_max_lower_estimate_ppm"],
        area_max_ppm=max(r[x]["area_sample_max_ppm"] for x in ("ref_to_dec", "dec_to_ref")),
        f500=r["thresholds"][1]["f_score"],
        precision500=r["thresholds"][1]["precision"],
        recall500=r["thresholds"][1]["recall"],
        boundary_edges=r["decoded"]["boundary_edges"],
        intersection_pairs=r["decoded"]["intersection_pairs"],
        **{
            k: f.get(k)
            for k in [
                "max_displacement_ppm",
                "area_correspondence_rms_ppm",
                "normal_p99_area_deg",
                "normal_ge90_count",
                "new_degenerates",
                "new_intersection_pairs",
                "margin_unproved_faces",
                "index_winding_reversals",
                "max_gap_growth_ppm",
            ]
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bunny", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 43, 101])
    opt = ap.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    cases = list(controls()) + (list(bunny(opt.bunny)) if opt.bunny else [])
    rows = []
    for name, ref, cand, tr, seams in cases:
        for seed in opt.seeds:
            r = evaluate(ref, cand, track=tr, seed=seed, samples=opt.samples, seams=seams)
            (opt.out / f"{name}_{seed}.json").write_text(
                json.dumps(r, indent=2, allow_nan=False) + "\n"
            )
            rows.append(row(name, seed, r))
        print(
            name,
            round(rows[-1]["p99_ppm"], 3),
            rows[-1]["new_degenerates"],
            rows[-1]["normal_ge90_count"],
            rows[-1]["intersection_pairs"],
            flush=True,
        )
    with (opt.out / "metrics.csv").open("w", newline="", encoding="utf-8") as out:
        wr = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
