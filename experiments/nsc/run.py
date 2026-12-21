"""Reproducible NSC workspace runner (Linux x86-64 / WSL2)."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import assets

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SMOKE = ["local_steps train", "isolate", "eval10"]
REVIEW = [
    "replay10",
    "cross",
    "hybrid_encode",
    "hybrid_test",
    "weld_encode",
    "hybrid_test weld",
    "verify_streams",
    "derived",
    "cpu",
]
FULL = [
    "learn",
    "erun",
    "isolate",
    "eval10",
    "expand",
    "fair",
    "repair",
    "fallback",
    "balanced",
    "isolate",
    "eval10",
    "probes",
    "motion",
    "gpu_test",
    "bitplanes",
    "bundle",
    "rewrap",
    "summary",
    "rxstats",
    "masktest",
    "analysis10",
    "webexport",
]


def count(path):
    with path.open(newline="") as f:
        return sum(1 for row in csv.DictReader(f))


def verify(out, profile, config):
    if profile == "smoke":
        cases = [json.loads(f.read_text()) for f in (out / "raw/eval").glob("*.json")]
        counts = {"streams": len(cases), "views": sum(len(x["views"]) for x in cases)}
        if counts != {"streams": 4, "views": 40}:
            raise RuntimeError(counts)
    else:
        base = out / ("res" if profile == "review" else "raw")
        expected = config["expected"][profile]
        counts = {name: count(base / (name + ".csv")) for name in expected}
        if counts != expected:
            raise RuntimeError(f"Incomplete run: {counts}, expected {expected}")
        if profile == "review":
            with (base / "rewrapped.csv").open() as f:
                if any(r["exact"] != "True" for r in csv.DictReader(f)):
                    raise RuntimeError("A reversible transport trial did not recover its input")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["smoke", "review", "full"])
    parser.add_argument("--out", type=Path, help="New directory only")
    parser.add_argument("--cache", type=Path, default=REPO / "data/nsc")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not __debug__ or sys.version_info[:2] != (3, 12) or platform.system() != "Linux":
        raise SystemExit("Use CPython 3.12 without -O under Linux x86-64 / WSL2.")
    profile = args.profile
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    out = (args.out or REPO / "runs" / f"nsc-{profile}-{stamp}").resolve()
    if out.exists():
        raise SystemExit(f"Choose a NEW output path. Existing directory: {out}")
    out.mkdir(parents=True)
    print(f"Run directory: {out}", flush=True)
    for directory in ("src", "config", "reference", "gpu", "vendor", "web", "review"):
        shutil.copytree(
            HERE / directory, out / directory, ignore=shutil.ignore_patterns("__pycache__")
        )
    for directory in ("raw", "rewrap", "files", "res"):
        (out / directory).mkdir()
    shutil.copy2(HERE / "build.sh", out)
    cfg = json.loads((out / "config/experiment.json").read_text())
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        LP_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
        MKL_CBWR="AVX2",
        PYTHONPATH=str(out / "src"),
        LIBGL_ALWAYS_SOFTWARE="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=False
    )
    state = {
        "profile": profile,
        "git": rev.stdout.strip() or None,
        "utc": stamp,
        "python": sys.version,
        "os": platform.platform(),
        "stages": [],
        "renderer_policy": "EGL software reference; native GPU is a separate invocation",
    }

    def save():
        (out / "run.json").write_text(json.dumps(state, indent=2) + "\n")

    def stage(label, cmd):
        filename = out / "raw" / f"{label}.log"
        print(f"  {label}", flush=True)
        start = time.monotonic()
        with filename.open("w") as f:
            result = subprocess.run(
                cmd, cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT, check=False
            )
        state["stages"].append(
            {
                "name": label,
                "exit": result.returncode,
                "seconds": round(time.monotonic() - start, 3),
            }
        )
        save()
        if result.returncode:
            print(filename.read_text(errors="replace")[-2500:], file=sys.stderr)
            raise RuntimeError(f"{label} failed. Log: {filename}")

    state["status"] = "running"
    save()
    try:
        if profile != "smoke":
            print("  Checking public assets and preparing reference surfaces", flush=True)
            assets.prepare(args.cache.resolve(), out / "inputs", args.offline)
        stage("build", ["bash", "build.sh"])
        stage(
            "environment",
            [
                sys.executable,
                "-c",
                """import importlib.metadata as md
from draw import Draw
c=Draw(192).ctx
print(c.info["GL_RENDERER"],c.info["GL_VERSION"])
for k in "numpy scipy pillow torch scikit-learn pandas moderngl glcontext libigl point-cloud-utils astc-encoder-py".split():
 print(k, md.version(k))""",
            ],
        )
        stages = {"smoke": SMOKE, "review": REVIEW, "full": FULL}[profile]
        for i, spec in enumerate(stages + ["local_steps export " + profile]):
            name, *options = spec.split()
            folder = "review" if name in {s.split()[0] for s in REVIEW} else "src"
            label = {"learn": "fit", "erun": "Efit"}.get(name, name)
            if (out / "raw" / f"{label}.log").exists():
                label += "_" + str(i)
            stage(label, [sys.executable, "-u", f"{folder}/{name}.py", *options])
        state["counts"] = verify(out, profile, cfg)
        state["status"] = "complete"
        print(json.dumps(state["counts"]), flush=True)
    except BaseException as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        save()
    print(f"Complete. See {out}/run.json and {out}/gpu-inputs")


if __name__ == "__main__":
    main()
