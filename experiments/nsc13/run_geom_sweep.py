"""Phase 1B: Fair multi-pose geometry compression sweep on Whirlwind-4K (Routes A/B/C/GPU)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/nsc12"))
import mesh_ops as M12
import glb_scene as GS
import geom_codecs as GC


def run_geom_sweep(run_dir: Path, hero_path: Path):
    scene = GS.load_glb_scene("Whirlwind-4K", hero_path)
    mo = M12.MeshOpt(REPO / "runs/nsc13-20261222T041000Z/build/meshoptimizer.dll")
    rows = []
    for q_bits in (12, 14, 16):
        variants = ("trad_meshopt", "trad_posdict", "nsc12_pathB", "nsc12_posdict_mpara", "gpu_aabb_B64") if q_bits == 16 else ("trad_meshopt", "nsc12_pathB", "nsc12_posdict_mpara")
        for var in variants:
            res = GC.encode_scene_geometry(scene, mo, var, q_bits=q_bits, apply_repair=(q_bits == 16))
            row = {
                "asset": "Whirlwind-4K", "variant": var, "q_bits": q_bits,
                "pos_idx_B": res["pos_idx_bytes"], "repair_B": res["repair_bytes"],
                "invariant_B": res["invariant_bytes"], "total_geom_pkg_B": res["total_geom_pkg_bytes"],
                "encode_s": res["encode_s"],
            }
            for pl in ("bind", "anim25", "anim65"):
                pm = res["pose_metrics"][pl]
                row[f"{pl}_p99_ppm"] = round(pm["p99_ppm"], 3)
                row[f"{pl}_area_deg"] = round(pm["area_norm_deg"], 4)
                row[f"{pl}_flips"] = pm["flips"]
                row[f"{pl}_deg"] = pm["new_deg"]
            rows.append(row)
            print(
                f"[Geom] Q{q_bits} {var:20s} | pos+idx={res['pos_idx_bytes']:7d}B | repair={res['repair_bytes']:4d}B | "
                f"pkg={res['total_geom_pkg_bytes']:7d}B | bind_p99={row['bind_p99_ppm']:.2f}ppm anim25_p99={row['anim25_p99_ppm']:.2f}ppm | "
                f"flips(b/25)={row['bind_flips']}/{row['anim25_flips']}",
                flush=True,
            )

    m_dir = run_dir / "metrics"
    m_dir.mkdir(parents=True, exist_ok=True)
    with (m_dir / "geom_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    run_geom_sweep(REPO / "runs/nsc13-20261222T041000Z", REPO / "data/nsc13/ready/Whirlwind-4K.glb")
