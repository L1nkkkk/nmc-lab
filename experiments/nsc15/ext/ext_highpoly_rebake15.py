"""Test 0.25/0.50 high-base-ratio + disp8 + physical BC5 normal rebaking against strict quality gates."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from ext_common import DEFAULT_LIB, DEFAULT_NIGHT, DEFAULT_READY, eval_gates, write_csv

PY = sys.executable
N15 = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ready", type=Path, default=DEFAULT_READY)
    p.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    p.add_argument("--out", type=Path, default=DEFAULT_NIGHT / "extensions" / "high_rebake")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    specs = [
        ("Beast-quarter-rebake-17", "Beast", 0.25, 1, "crease", "rebake"),
        ("Beast-half-rebake-17", "Beast", 0.50, 0, "flat", "rebake"),
        ("Beast-half-disp8-17", "Beast", 0.50, 1, "crease", "rebake"),
        ("Whirlwind-4K-quarter-rebake-17", "Whirlwind-4K", 0.25, 1, "crease", "rebake"),
        ("Whirlwind-4K-half-rebake-17", "Whirlwind-4K", 0.50, 0, "flat", "rebake"),
    ]

    rows = []
    for name, asset, ratio, lvl, style, var in specs:
        cdir = a.out / name
        cdir.mkdir(parents=True, exist_ok=True)
        job = dict(
            asset=asset,
            ratio=ratio,
            level=lvl,
            protect=True,
            permissive=False,
            teacher="uv",
            style=style,
            seed=17,
            resolution=128,
            points=100000,
            steps=4000,
            weight=0.1,
            poses=[0.25, 0.65, 0.85],
            samples=100000,
            kind="dn",
            variant=var,
        )
        (cdir / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
        subprocess.run(
            [PY, "-u", str(N15 / "trial15.py"), "--job", str(cdir / "job.json"), "--lib", str(a.lib), "--ready", str(a.ready), "--device", "cuda"],
            cwd=cdir,
            check=True,
        )
        screen = cdir / "screen"
        subprocess.run(
            [
                PY, "-u", str(N15 / "view15.py"),
                "--archive", str(cdir / "surface.n15"),
                "--glb", str(a.ready / f"{asset}.glb"),
                "--out", str(screen),
                "--lib", str(a.lib),
                "--device", "cuda",
                "--isolate", "--reps", "32",
            ],
            cwd=cdir,
            check=True,
        )
        import csv
        res = json.loads((cdir / "result.json").read_text(encoding="utf-8"))
        with (screen / "views.csv").open(encoding="utf-8-sig") as f:
            vs = [r for r in csv.DictReader(f) if r["variant"] == "pbr"]
        res["case"] = name
        res["mean_db"] = sum(float(x["psnr_db"]) for x in vs) / len(vs)
        res["min_frame_db"] = min(float(x["psnr_db"]) for x in vs)
        res["worst_roi_db"] = min(float(x["roi_psnr_db"]) for x in vs)
        res["min_edge"] = min(float(x["roi_edge_corr"]) for x in vs)
        res["min_iou"] = min(float(x["iou"]) for x in vs)
        res["min_sharp_ratio"] = min(float(x["roi_sharp_ratio"]) for x in vs)
        res["max_sharp_ratio"] = max(float(x["roi_sharp_ratio"]) for x in vs)
        res.update(eval_gates(res))
        rows.append(res)
        print(f"[HIGH_REBAKE] {name}: P99={res['p99']:.1f}, ang={res['angle']:.2f}, worst_ROI={res['worst_roi_db']:.2f}, pre={res['pass_precheck_any_ratio']}, strict={res['pass_strict_any_ratio']}", flush=True)
    write_csv(a.out / "high_rebake_summary.csv", rows)


if __name__ == "__main__":
    main()
