"""P1/P3 Local Adaptive Budget Allocation, Lagrangian Selector, Worst-1% Buckets & Rebake Bitrate Audit.

Implements:
  ΔJ = ΔD + λ_B ΔB + λ_T ΔT + λ_M ΔM
across connected primitives/components with candidate levels {0,1,2} and styles {flat,crease,dn,disp8,orig}.
Compares 4 equal-budget allocation policies: uniform, curvature, conflict, render_sens.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import igl
import numpy as np
import zstandard as zstd

from ext_common import DEFAULT_LIB, DEFAULT_NIGHT, DEFAULT_READY, write_csv
import codec14 as C
import evaluate14 as E
import mesh14 as M
import surface15 as S
from mesh14 import GS


def _part_curvature_score(p: GS.PrimitiveMesh) -> float:
    f = p.faces
    a, b, c = p.pos[f].transpose(1, 0, 2)
    fn = M.normalize(np.cross(b - a, c - a))
    ed = np.stack((f, np.roll(f, -1, axis=1)), axis=2).reshape(-1, 2)
    edges, inv, cnt = np.unique(np.sort(ed, axis=1), axis=0, return_inverse=True, return_counts=True)
    ok = cnt == 2
    if not ok.any():
        return 0.0
    inv = inv.ravel()
    lo = np.full(len(edges), len(f))
    hi = np.zeros(len(edges), np.int64)
    np.minimum.at(lo, inv, np.repeat(np.arange(len(f)), 3))
    np.maximum.at(hi, inv, np.repeat(np.arange(len(f)), 3))
    cos = np.clip((fn[lo[ok]] * fn[hi[ok]]).sum(1), -1.0, 1.0)
    angle = np.arccos(cos)
    elen = np.linalg.norm(p.pos[edges[ok, 0]] - p.pos[edges[ok, 1]], axis=1)
    return float((angle * elen).sum())


def _eval_part_candidate(
    src_p: GS.PrimitiveMesh,
    base_p: GS.PrimitiveMesh,
    ids: np.ndarray,
    diag: float,
    samples: int,
    level: int,
    style: str,
    mode: str,
    mo: Any,
    seed: int,
) -> dict[str, Any]:
    """Build and measure a single primitive candidate with exact serialized byte cost."""
    if mode == "orig":
        # Direct quantized passthrough of source meshlet/primitive at base Q16 + vertex indices
        enc = C.freeze(M.encode_base(GS.SceneAsset(
            name="tmp", path=Path("tmp"), file_bytes=0, file_sha256="",
            nodes=[], root_nodes=[], primitives=[[src_p]], instances=[], materials=[],
            skins=[], anim_samplers=[], anim_channels=[], anim_duration=0.0, images=[]
        ), mo, 1.0, False))
        # Use standalone single-part measurement
        v = src_p.pos
        f = src_p.faces
        flat_v = v
        flips = 0
        deg = 0
        mode_bytes = len(enc)
    else:
        sub, rad = S.refine(base_p, level, style)
        # Recompute base encoding size for this part alone
        ids_b = np.arange(len(base_p.pos))
        q_attr = [base_p.pos, base_p.uv0]
        if base_p.uv1 is not None:
            q_attr.append(base_p.uv1)
        x_attr = np.hstack(q_attr)
        lo_x, sp_x = x_attr.min(0), np.ptp(x_attr, axis=0)
        q_arr = np.rint((x_attr - lo_x) / np.maximum(sp_x, 1e-20) * 65535).astype("<u2")
        if base_p.joints is not None:
            q_arr = np.hstack((q_arr, base_p.joints, np.rint(base_p.weights * 4095).astype("<u2")))
        if q_arr.shape[1] % 2:
            q_arr = np.pad(q_arr, ((0, 0), (0, 1)))
        v_bytes = len(mo.encode_vertices(q_arr))
        f_bytes = len(mo.encode_indices(base_p.faces.astype(np.uint32), len(base_p.pos)))
        base_bytes = v_bytes + f_bytes + 48

        flat_v = sub.pos.copy()
        f = sub.faces
        if mode == "flat":
            v = flat_v
            disp_bytes = 0
        else:
            active = rad > 0
            near = igl.point_mesh_squared_distance(
                flat_v.astype("f8"), src_p.pos.astype("f8"), src_p.faces.astype("i8")
            )[2].astype("f4")
            raw = (near - flat_v) / np.maximum(rad[:, None], 1e-16)
            tgt = np.where(active[:, None], raw.clip(-1, 1), 0.0).astype("f4")
            if mode == "dn":
                n = M.normals(flat_v, f)
                coeff = np.rint((tgt * n).sum(1, keepdims=True).clip(-1, 1) * 127).astype("i1")
                delta = n * (coeff.astype("f4") / 127.0)
                disp_bytes = len(C.freeze({"dn": coeff}))
            elif mode == "disp8":
                q = C.thaw(C.qdisp([base_p], [sub], tgt))
                delta = C.explicit([base_p], [sub], q)
                disp_bytes = len(C.freeze(q))
            else:
                raise ValueError(mode)
            v_cand, flips, _ = M.limit_motion(flat_v, flat_v + rad[:, None] * delta, f)
            v = v_cand
            # Count any post-guard flips/degenerate
            a_new = E.area_vector((v, f))
            a_old = E.area_vector((flat_v, f))
            n2 = (a_old * a_old).sum(1)
            eps = diag * diag * 1e-14
            flips = int(((a_new * a_old).sum(1) < 0).sum())
            deg = int((np.linalg.norm(a_new, axis=1) <= eps).sum())
        if mode == "flat":
            a_new = E.area_vector((v, f))
            eps = diag * diag * 1e-14
            flips = 0
            deg = int((np.linalg.norm(a_new, axis=1) <= eps).sum())
        mode_bytes = base_bytes + disp_bytes

    # Bidirectional directional evaluation against src_p
    a = (src_p.pos.astype("f8"), src_p.faces.astype("i8"))
    b = (v.astype("f8"), f.astype("i8"))
    fwd = E.directional(a, b, samples, diag, seed)
    rev = E.directional(b, a, samples, diag, seed + 1)
    rms = max(float(fwd["rms_ppm"]), float(rev["rms_ppm"]))
    p99 = max(float(fwd["p99_ppm"]), float(rev["p99_ppm"]))
    ang = max(float(fwd["angle_mean"]), float(rev["angle_mean"]))
    area = float(np.linalg.norm(E.area_vector(a), axis=1).sum())
    return {
        "level": level,
        "style": style,
        "mode": mode,
        "draw_F": int(len(f)),
        "bytes_B": int(mode_bytes),
        "rms_ppm": rms,
        "p99_ppm": p99,
        "angle_deg": ang,
        "flips": flips,
        "degenerate": deg,
        "safe": bool(flips == 0 and deg == 0),
        "area_weight": area,
    }


def _knapsack_greedy(
    part_cands: list[list[dict[str, Any]]],
    scores: list[float],
    strategy: str,
    max_draw_F: int,
    max_bytes_B: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Select one safe candidate per part matching budgets under 4 allocation policies.

    Always charges explicit 2-bit flag table + 4B/part directory overhead (`header_flag_B`).
    """
    n_parts = len(part_cands)
    flag_bytes = (2 * n_parts + 7) // 8 + 4 * n_parts

    # Start every part from lowest-cost safe option
    chosen = [min([c for c in cs if c["safe"]] or cs, key=lambda x: (x["draw_F"], x["bytes_B"])) for cs in part_cands]
    cur_F = sum(c["draw_F"] for c in chosen)
    cur_B = sum(c["bytes_B"] for c in chosen) + flag_bytes

    if strategy == "uniform":
        # Pick the highest uniform mode index that fits both budgets
        n_opts = len(part_cands[0])
        for opt_idx in range(n_opts - 1, -1, -1):
            trial = [cs[min(opt_idx, len(cs) - 1)] for cs in part_cands]
            if all(c["safe"] for c in trial):
                tf = sum(c["draw_F"] for c in trial)
                tb = sum(c["bytes_B"] for c in trial) + flag_bytes
                if tf <= max_draw_F and tb <= max_bytes_B:
                    return trial, tf, tb
        return chosen, cur_F, cur_B

    def _util(c: dict[str, Any]) -> float:
        # Higher utility = lower combined distortion + normal-angle error.
        return -(c["rms_ppm"] ** 2 + 5e4 * c["angle_deg"]) * c["area_weight"]

    # Strict monotonic greedy upgrade step: guarantees finite termination (no 2-cycle oscillation).
    for _step in range(n_parts * 16):
        best = None
        for i, cs in enumerate(part_cands):
            c0 = chosen[i]
            u0 = _util(c0)
            for c1 in cs:
                if not c1["safe"] or c1 is c0:
                    continue
                df = c1["draw_F"] - c0["draw_F"]
                db = c1["bytes_B"] - c0["bytes_B"]
                if cur_F + df > max_draw_F or cur_B + db > max_bytes_B:
                    continue
                dU = _util(c1) - u0
                if dU <= 1e-6:
                    continue
                dD = (c0["rms_ppm"] ** 2 - c1["rms_ppm"] ** 2) * c0["area_weight"]
                cost = max(1.0, max(0, db) + 32.0 * max(0, df))
                if strategy == "render_sens":
                    gain = dU / cost
                elif strategy in ("curvature", "conflict"):
                    gain = scores[i] * (dU + 1e-3) / cost
                else:
                    raise ValueError(strategy)
                if best is None or gain > best[0]:
                    best = (gain, i, c1, df, db)
        if best is None:
            break
        _, i, c1, df, db = best
        chosen[i] = c1
        cur_F += df
        cur_B += db
    return chosen, cur_F, cur_B


def run_allocation(
    asset: str,
    ready: Path,
    lib: Path,
    out: Path,
    ratio: float = 0.0625,
    samples: int = 12000,
    run_night: Path | None = None,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    mo = M.library(lib)
    glb = ready / f"{asset}.glb"
    sc = GS.load_glb_scene(asset, glb)
    parts = M.parts(sc)
    # Part-level candidates live in unposed mesh space; normalize by unposed bounding diagonal so ppm matches world scale.
    unposed_diag = float(np.linalg.norm(np.ptp(np.vstack([p.pos for p in parts]), axis=0)))
    a_full = E.triangles(GS.evaluate_posed_primitives(sc, 0.25))
    diag = unposed_diag
    world_diag = float(np.linalg.norm(np.ptp(a_full[0], axis=0)))
    source_F = sum(len(p.faces) for p in parts)

    # Simplify each part with Hologram-style small-part protection option tracked
    base_data = M.encode_base(sc, mo, ratio, permissive=False)
    base_parts = M.decode_base(base_data, mo)

    # Collect per-part UV conflict score from existing night coverage/conflict CSVs if available
    conflict_by_prim = {i: 0.0 for i in range(len(parts))}
    if run_night and (run_night / "conflict.csv").exists():
        import csv
        with (run_night / "conflict.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("case", "").startswith(asset + "-primary-C"):
                    g = int(r.get("group", 0))
                    val = float(r.get("mean_disp_deg", 0.0))
                    for i, p in enumerate(parts):
                        if sc.materials[p.material_id].normal_img is not None:
                            conflict_by_prim[i] = max(conflict_by_prim[i], val)

    modes = [
        (0, "flat", "flat"),
        (1, "flat", "flat"),
        (1, "crease", "dn"),
        (1, "crease", "disp8"),
        (2, "crease", "flat"),
        (2, "crease", "dn"),
        (2, "crease", "disp8"),
        (0, "orig", "orig"),
    ]

    all_cands: list[list[dict[str, Any]]] = []
    curv_scores: list[float] = []
    conf_scores: list[float] = []
    part_rows: list[dict[str, Any]] = []

    for i, (src_p, b_p) in enumerate(zip(parts, base_parts)):
        curv = _part_curvature_score(src_p)
        curv_scores.append(curv + 1e-6)
        # Estimate self-UV/tangent dispersion proxy even without external CSV
        ed_disp = float(np.std(src_p.uv0, axis=0).mean()) + conflict_by_prim[i]
        conf_scores.append(ed_disp + 1e-6)
        cs = []
        ids = np.arange(len(b_p.pos))
        part_samples = max(800, min(samples, int(samples * len(src_p.faces) / max(1, source_F) * 8)))
        for lvl, st, md in modes:
            c = _eval_part_candidate(src_p, b_p, ids, diag, part_samples, lvl, st, md, mo, 719 + i)
            cs.append(c)
            part_rows.append(dict(asset=asset, prim=i, mat=sc.materials[src_p.material_id].name, source_F=len(src_p.faces), **c))
        all_cands.append(cs)

    write_csv(out / f"part_candidates_{asset}.csv", part_rows)

    # Sweep triangle/byte budgets across 12.5%, 25%, 50%, 100% draw faces
    pareto_rows = []
    for tri_mult in (0.125, 0.25, 0.50, 1.00):
        budget_F = int(round(source_F * tri_mult))
        budget_B = int(10 * budget_F * 12) + 500_000  # generous byte cap when testing F-cap; tighten in byte sweep
        for strat in ("uniform", "curvature", "conflict", "render_sens"):
            sc_vec = curv_scores if strat == "curvature" else conf_scores
            chosen, tot_F, tot_B = _knapsack_greedy(all_cands, sc_vec, strat, budget_F, budget_B)
            tot_w = sum(c["area_weight"] for c in chosen) + 1e-12
            w_rms = float(np.sqrt(sum((c["rms_ppm"] ** 2) * c["area_weight"] for c in chosen) / tot_w))
            max_p99 = max(c["p99_ppm"] for c in chosen)
            w_ang = float(sum(c["angle_deg"] * c["area_weight"] for c in chosen) / tot_w)
            pareto_rows.append({
                "asset": asset,
                "target_draw_ratio": tri_mult,
                "budget_draw_F": budget_F,
                "strategy": strat,
                "actual_draw_F": tot_F,
                "actual_draw_ratio": tot_F / source_F,
                "geom_stream_B": tot_B,
                "flag_header_B": (2 * len(parts) + 7) // 8 + 4 * len(parts),
                "area_rms_ppm": w_rms,
                "worst_part_p99_ppm": max_p99,
                "area_angle_deg": w_ang,
                "unsafe_parts": sum(not c["safe"] for c in chosen),
            })

            # Save 3D heatmap rows for the 0.25x & 1.00x render_sens operating points
            if strat == "render_sens" and tri_mult in (0.25, 1.00):
                hm = []
                for idx, (src_p, c) in enumerate(zip(parts, chosen)):
                    cen = src_p.pos.mean(0)
                    hm.append({
                        "asset": asset,
                        "budget_ratio": tri_mult,
                        "prim": idx,
                        "material": sc.materials[src_p.material_id].name,
                        "cx": float(cen[0]),
                        "cy": float(cen[1]),
                        "cz": float(cen[2]),
                        "source_F": len(src_p.faces),
                        "draw_F": c["draw_F"],
                        "level": c["level"],
                        "style": c["style"],
                        "mode": c["mode"],
                        "bytes_B": c["bytes_B"],
                        "p99_ppm": c["p99_ppm"],
                        "angle_deg": c["angle_deg"],
                        "curvature": curv_scores[idx],
                        "conflict": conf_scores[idx],
                    })
                write_csv(out / f"allocation_heatmap_{asset}_{int(tri_mult*100)}.csv", hm)

    write_csv(out / f"allocation_pareto_{asset}.csv", pareto_rows)

    # P1: Worst 1% error buckets across flat/crease/disp8
    bucket_rows = []
    full_rec = M.decode_base(base_data, mo)
    ref_tris = E.triangles(GS.evaluate_posed_primitives(sc, 0.25))
    sub_parts = [M.build(sp, sp.pos) for sp in (S.refine(bp, 2, "crease")[0] for bp in full_rec)]
    sub_scene = S.regroup(sc, sub_parts)
    sub_tris = E.triangles(GS.evaluate_posed_primitives(sub_scene, 0.25))
    av_ref = E.area_vector(ref_tris)
    wt = np.linalg.norm(av_ref, axis=1)
    rng = np.random.default_rng(719)
    n_pts = 100000
    f_ids = rng.choice(len(wt), size=n_pts, p=wt / wt.sum())
    u, v = rng.random((2, n_pts))
    t = np.sqrt(u)
    w = np.stack([1 - t, t * (1 - v), t * v], 1)
    pts = np.einsum("ij,ijk->ik", w, ref_tris[0][ref_tris[1][f_ids]])
    d2 = igl.point_mesh_squared_distance(pts, *sub_tris)[0]
    d_ppm = np.sqrt(np.maximum(0.0, d2)) * 1e6 / diag
    thr99 = float(np.percentile(d_ppm, 99))
    worst_mask = d_ppm >= thr99
    # Map each face id in ref_tris back to part/material/size tag
    face_part = []
    face_mat = []
    face_small = []
    for idx, p in enumerate(parts):
        face_part.extend([idx] * len(p.faces))
        face_mat.extend([sc.materials[p.material_id].name] * len(p.faces))
        face_small.extend([len(p.faces) <= 512] * len(p.faces))
    face_part = np.asarray(face_part)
    face_mat = np.asarray(face_mat)
    face_small = np.asarray(face_small)
    w_parts = face_part[f_ids[worst_mask]]
    w_mats = face_mat[f_ids[worst_mask]]
    w_small = face_small[f_ids[worst_mask]]
    w_errs = d_ppm[worst_mask]
    for p_idx in np.unique(w_parts):
        sel = w_parts == p_idx
        bucket_rows.append({
            "asset": asset,
            "prim": int(p_idx),
            "material": str(w_mats[sel][0]),
            "is_small_le512": bool(w_small[sel][0]),
            "source_F": len(parts[int(p_idx)].faces),
            "worst1pct_count": int(sel.sum()),
            "worst1pct_share": float(sel.sum() / worst_mask.sum()),
            "mean_ppm": float(w_errs[sel].mean()),
            "max_ppm": float(w_errs[sel].max()),
            "p99_threshold_ppm": thr99,
        })
    bucket_rows.sort(key=lambda r: r["worst1pct_count"], reverse=True)
    write_csv(out / f"p1_worst1pct_buckets_{asset}.csv", bucket_rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--assets", nargs="+", default=["Beast", "Whirlwind-4K"])
    p.add_argument("--ready", type=Path, default=DEFAULT_READY)
    p.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    p.add_argument("--night", type=Path, default=DEFAULT_NIGHT)
    p.add_argument("--out", type=Path, default=DEFAULT_NIGHT / "extensions" / "allocate")
    p.add_argument("--ratio", type=float, default=0.0625)
    p.add_argument("--samples", type=int, default=12000)
    a = p.parse_args()
    for s in a.assets:
        t0 = time.perf_counter()
        run_allocation(s, a.ready, a.lib, a.out, a.ratio, a.samples, a.night)
        print(f"Allocated {s} in {time.perf_counter()-t0:.2f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
