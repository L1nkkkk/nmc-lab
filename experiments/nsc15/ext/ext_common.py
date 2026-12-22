"""Shared helpers and validation gates for NSC 15 agent extensions."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

EXT_DIR = Path(__file__).resolve().parent
NSC15_DIR = EXT_DIR.parent
ROOT = NSC15_DIR.parents[1]

for sub in ("nsc15", "nsc14", "nsc13", "nsc12"):
    p = str(ROOT / "experiments" / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_READY = Path(r"C:\Users\Link\Dev\NSCLab\nmc-lab\data\nsc13\ready")
DEFAULT_LIB = Path(r"C:\Users\Link\Dev\NSCLab\nmc-lab\runs\nsc13-20261222T041000Z\build\meshoptimizer.dll")
DEFAULT_NIGHT = ROOT / "runs" / "nsc15-night"

TARGET_BUDGETS_MB = (45.0, 64.0, 92.0, 176.0)
AUX_WHIRLWIND_BC47_B = 19_012_908


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if cols:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def eval_gates(row: dict[str, Any]) -> dict[str, Any]:
    """Evaluate frozen NSC14 precheck and NSC15 strict gates honestly."""
    p99 = float(row.get("p99", float("inf")))
    angle = float(row.get("angle", float("inf")))
    flips = int(row.get("flips", -1))
    deg = int(row.get("degenerate", -1))
    lost = int(row.get("lost", -1))
    ratio = float(row.get("actual_base_ratio", 1.0))
    iou = float(row.get("min_iou", 0.0))
    mean_db = float(row.get("mean_db", 0.0))
    worst_roi_db = float(row.get("worst_roi_db", 0.0))
    min_frame_db = float(row.get("min_frame_db", mean_db))
    min_edge = float(row.get("min_edge", 0.0))
    sharp_lo = float(row.get("min_sharp_ratio", row.get("sharp_ratio", 0.0)))
    sharp_hi = float(row.get("max_sharp_ratio", row.get("sharp_ratio", 99.0)))
    albedo_mae = row.get("max_albedo_mae_u8")
    albedo_ok = True if albedo_mae is None else (float(albedo_mae) <= 3.0)

    geom_pre = bool(p99 <= 1000.0 and angle <= 5.0 and flips == 0 and deg == 0 and lost == 0)
    geom_strict = bool(geom_pre and p99 <= 500.0 and angle < 4.0)
    mat_pre = bool(
        iou >= 0.99
        and mean_db >= 32.0
        and worst_roi_db >= 28.0
        and min_frame_db >= 28.0
        and min_edge >= 0.90
        and 0.90 <= sharp_lo
        and sharp_hi <= 1.10
        and albedo_ok
    )
    mat_strict = bool(mat_pre and worst_roi_db >= 32.0)
    base_le_10pct = bool(ratio <= 0.1005)
    return {
        "geom_precheck": geom_pre,
        "geom_strict": geom_strict,
        "mat_precheck": mat_pre,
        "mat_strict": mat_strict,
        "base_le_10pct": base_le_10pct,
        "pass_precheck_10pct": bool(geom_pre and mat_pre and base_le_10pct),
        "pass_precheck_any_ratio": bool(geom_pre and mat_pre),
        "pass_strict_10pct": bool(geom_strict and mat_strict and base_le_10pct),
        "pass_strict_any_ratio": bool(geom_strict and mat_strict),
    }


def decode_ns13_fixed(ns13_path: Path, src_sc: Any, mo: Any):
    """Decode .ns13 container and restore source instance world transforms (fixes Beast root bug)."""
    from dataclasses import replace
    import container13 as C13
    import runtime_eval13 as old

    data = C13.load_ns13(ns13_path)
    rec = old._decode_scene_asset_from_ns13(data, mo)
    if rec.name != src_sc.name:
        raise ValueError(f"Asset mismatch: {rec.name} vs {src_sc.name}")
    if len(rec.instances) == len(src_sc.instances):
        fixed_instances = [
            replace(inst, world_matrix=src_inst.world_matrix.copy())
            for inst, src_inst in zip(rec.instances, src_sc.instances)
        ]
        rec = replace(rec, instances=fixed_instances)
    return rec, data


def pose_metrics_free(src: Any, recovered: Any, poses: list[float], samples: int, baseline: Any = None) -> list[dict[str, Any]]:
    """Bidirectional surface metrics without assuming recovered vertex/face index ordering matches src."""
    import evaluate14 as E
    from mesh14 import GS

    rows = []
    for t in poses:
        a = E.triangles(GS.evaluate_posed_primitives(src, t))
        b = E.triangles(GS.evaluate_posed_primitives(recovered, t))
        diag = float(np.linalg.norm(np.ptp(a[0], axis=0)))
        n = E.area_vector(b)
        rev = 0
        if baseline is not None:
            b0 = E.triangles(GS.evaluate_posed_primitives(baseline, t))
            if np.array_equal(b[1], b0[1]):
                n0 = E.area_vector(b0)
                rev = int(((n * n0).sum(1) < 0).sum())
        row: dict[str, Any] = {
            "pose": t,
            "draw_F": len(b[1]),
            "samples": samples,
            "reversed": rev,
            "degenerate": int((np.linalg.norm(n, axis=1) <= diag * diag * 1e-14).sum()),
        }
        for k, A, B in [("fwd", a, b), ("rev", b, a)]:
            d = E.directional(A, B, samples, diag, 719)
            row.update({f"{k}_{key}": float(val) for key, val in d.items()})
        row["p99"] = max(row["fwd_p99_ppm"], row["rev_p99_ppm"])
        row["angle"] = max(row["fwd_angle_mean"], row["rev_angle_mean"])
        rows.append(row)
    return rows


def append_bc5_byte_audit(row: dict[str, Any], raw_bytes: int, zstd_bytes: int) -> dict[str, Any]:
    return {**row, "bc5_raw_B": raw_bytes, "bc5_zstd9_B": zstd_bytes}
