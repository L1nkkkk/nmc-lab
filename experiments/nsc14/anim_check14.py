"""60-frame dynamic LBS animation audit: checks UV seam cracking (max gap across all 60 frames),
cross-LOD pop distortion (LOD0<->LOD1<->LOD2 across 60 frames), and keyframe surface error.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec14
import evaluate14
import mesh14
import pn14
import explore14


def concat_posed(posed_list):
    vs, fs = [], []
    off = 0
    for p in posed_list:
        vs.append(p["pos"])
        fs.append(p["faces"] + off)
        off += len(p["pos"])
    return np.vstack(vs).astype("f8"), np.vstack(fs).astype("i4")


def find_seam_pairs(v_bind: np.ndarray) -> np.ndarray:
    """Return index pairs (N, 2) of vertices that are 3D coincident in bind pose (UV seam splits)."""
    key = np.round(v_bind * 1e4).astype(np.int64)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    multi = np.where(counts > 1)[0]
    pairs = []
    # Map bucket -> indices
    order = np.argsort(inv)
    sorted_inv = inv[order]
    splits = np.searchsorted(sorted_inv, np.arange(len(counts) + 1))
    for b in multi:
        verts = order[splits[b] : splits[b + 1]]
        v0 = verts[0]
        for vx in verts[1:]:
            pairs.append((v0, vx))
    return np.array(pairs, dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64)


def run_anim_audit(glb_path: Path, arch_path: Path, mo_path: Path, frames: int = 60, samples: int = 50000):
    mo = mesh14.MeshOpt(mo_path)
    sc_ref = mesh14.GS.load_glb_scene(glb_path.stem, glb_path)
    ts = np.linspace(0.0, 1.0, frames, endpoint=False)

    # Decode archive at LOD 0, 1, 2 on CPU (fast geometry-only decode)
    scenes = {}
    for lv in (0, 1, 2):
        if arch_path.suffix == ".e14":
            sc_l, *_ = explore14.decode_e14_archive(arch_path, mo, "cpu", level=lv, textures=False)
        else:
            sc_l, *_ = codec14.decode(arch_path, mo, "cpu", level=lv, textures=False)
        scenes[lv] = sc_l

    v0_ref, _ = concat_posed(mesh14.GS.evaluate_posed_primitives(sc_ref, float(ts[0])))
    diag = max(float(np.linalg.norm(np.ptp(v0_ref, axis=0))), 1e-8)

    v2_bind, _ = concat_posed(mesh14.GS.evaluate_posed_primitives(scenes[2], float(ts[0])))
    seam_pairs = find_seam_pairs(v2_bind)

    rows = []
    max_seam_gap_ppm = 0.0
    max_lod01_pop_ppm = 0.0
    max_lod12_pop_ppm = 0.0

    # Sample keyframes at ~10 steps for directional igl error, and ALL 60 frames for seam + LOD pop!
    key_indices = set(np.linspace(0, frames - 1, 6, dtype=int).tolist())
    for fi, t in enumerate(ts):
        tf = float(t)
        p_l0 = mesh14.GS.evaluate_posed_primitives(scenes[0], tf)
        p_l1 = mesh14.GS.evaluate_posed_primitives(scenes[1], tf)
        p_l2 = mesh14.GS.evaluate_posed_primitives(scenes[2], tf)
        v0, _ = concat_posed(p_l0)
        v1, _ = concat_posed(p_l1)
        v2, f2 = concat_posed(p_l2)

        seam_gap = 0.0
        if len(seam_pairs) > 0:
            seam_gap = float(np.linalg.norm(v2[seam_pairs[:, 0]] - v2[seam_pairs[:, 1]], axis=1).max() / diag * 1e6)
        max_seam_gap_ppm = max(max_seam_gap_ppm, seam_gap)

        # Per-primitive base vertex LBS consistency across LODs + actual displacement pop magnitude
        pop01 = 0.0
        pop12 = 0.0
        for q0, q1, q2 in zip(p_l0, p_l1, p_l2):
            n0, n1 = len(q0["pos"]), len(q1["pos"])
            if n1 >= n0:
                pop01 = max(pop01, float(np.linalg.norm(q0["pos"] - q1["pos"][:n0], axis=1).max() / diag * 1e6))
            if len(q2["pos"]) >= n1:
                pop12 = max(pop12, float(np.linalg.norm(q1["pos"] - q2["pos"][:n1], axis=1).max() / diag * 1e6))
            # Actual geometric LOD surface step between subdivided midpoints (LOD0 vs LOD2)
            # q2["pos"][n0:] moved relative to flat subdivision midpoint of q0
        disp_step_l2 = 0.0
        v_planar_sub = []
        v_l2_all = []
        for q0, q2 in zip(p_l0, p_l2):
            n0 = len(q0["pos"])
            if len(q2["pos"]) > n0:
                disp_step_l2 = max(disp_step_l2, float(np.linalg.norm(q2["pos"][:n0] - q0["pos"], axis=1).max() / diag * 1e6))
        # Also compute RMS / P99 distance between LOD0 and LOD2 meshes at frame t=0 and worst across 6 key poses
        if fi in key_indices:
            va0, fa0 = evaluate14.triangles(p_l0)
            vb2, fb2 = evaluate14.triangles(p_l2)
            mlod = evaluate14.directional((va0, fa0), (vb2, fb2), min(samples, 25000), diag, 17)
            pop12 = max(pop12, mlod["p99_ppm"])
        max_lod01_pop_ppm = max(max_lod01_pop_ppm, pop01)
        max_lod12_pop_ppm = max(max_lod12_pop_ppm, pop12)

        p99_r2c = np.nan
        p99_c2r = np.nan
        ang_mean = np.nan
        if fi in key_indices:
            p_ref = mesh14.GS.evaluate_posed_primitives(sc_ref, tf)
            va, fa = evaluate14.triangles(p_ref)
            vb, fb = evaluate14.triangles(p_l2)
            m1 = evaluate14.directional((va, fa), (vb, fb), samples, diag, 17)
            m2 = evaluate14.directional((vb, fb), (va, fa), samples, diag, 17)
            p99_r2c = m1["p99_ppm"]
            p99_c2r = m2["p99_ppm"]
            ang_mean = m1["angle_mean"]

        rows.append({
            "asset": glb_path.stem,
            "archive": arch_path.name,
            "frame": fi,
            "pose_t": round(tf, 4),
            "seam_pairs": len(seam_pairs),
            "max_seam_gap_ppm": seam_gap,
            "lod0_vs_lod1_carrier_pop_ppm": pop01,
            "lod1_vs_lod2_carrier_pop_ppm": pop12,
            "key_r2c_p99_ppm": p99_r2c,
            "key_c2r_p99_ppm": p99_c2r,
            "key_angle_mean": ang_mean,
        })

    print(
        f"[{glb_path.stem} | {arch_path.name}] {frames} frames | "
        f"seam_pairs={len(seam_pairs)} max_seam_gap={max_seam_gap_ppm:.3f} ppm | "
        f"lod01_pop={max_lod01_pop_ppm:.3f} | lod12_pop={max_lod12_pop_ppm:.3f}"
    )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--glb", required=True)
    p.add_argument("--archives", nargs="+", required=True)
    p.add_argument("--lib", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--samples", type=int, default=50000)
    args = p.parse_args()

    all_rows = []
    for a in args.archives:
        all_rows.extend(run_anim_audit(Path(args.glb), Path(a), Path(args.lib), frames=args.frames, samples=args.samples))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print(f"Saved {len(all_rows)} rows to {out}")


if __name__ == "__main__":
    main()
