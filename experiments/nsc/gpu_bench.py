"""Run the original D/F kernel in desktop OpenGL. No training/codecs on the host."""

import argparse
import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import moderngl as gl
import numpy as np

HERE = Path(__file__).resolve().parent


def renderer_info(ctx):
    name = ctx.info["GL_RENDERER"]
    vendor = ctx.info["GL_VENDOR"]
    nvidia = "nvidia" in (vendor + " " + name).lower()
    if any(x in name.lower() for x in ("llvmpipe", "swiftshader", "softpipe", "gdi generic")):
        nvidia = False
    return {
        "renderer": name,
        "vendor": vendor,
        "gl": ctx.info["GL_VERSION"],
        "is_nvidia": nvidia,
        "platform": platform.platform(),
        "moderngl": gl.__version__,
    }


def check_input(data, ref):
    if data.dtype != np.float32 or ref.dtype != np.float32 or data.ndim != 1 or ref.ndim != 2:
        raise ValueError("Need float32 stream and reference")
    mode, c, h, k, n, first, wt, parents = map(int, data[:8])
    if not (
        mode in (0, 1)
        and c in (9, 11)
        and 0 < n < 65536
        and ref.shape == (n, c)
        and first == 8 + 2 * c
        and 0 < h <= 128
        and np.isfinite(data).all()
        and np.isfinite(ref).all()
    ):
        raise ValueError("Invalid tensor shapes or values")
    if mode == 0:
        if wt != first + n * (8 + c) or (len(data) - parents) % c:
            raise ValueError("Bad progressive layout")
        ids = data[first:wt].reshape(n, 8 + c)[:, :4]
        if ids.min() < 0 or ids.max() >= (len(data) - parents) // c:
            raise ValueError("Bad parent IDs")
    elif not (k in (4, 8, 12) and wt == first + n * k // 2 and len(data) == parents + k * 16 * c):
        raise ValueError("Bad RVQ layout")
    if parents != wt + (2 * c if mode == 0 else c) * h + h + h * c + c:
        raise ValueError("Bad MLP layout")


def kernel(ctx, shader, path, cfg, validate):
    with np.load(path, allow_pickle=False) as f:
        x, ref = f["stream"], f["reference"]
    check_input(x, ref)
    n = len(ref)
    a = ctx.buffer(x.tobytes())
    b = ctx.buffer(reserve=n * 48)
    a.bind_to_storage_buffer(0)
    b.bind_to_storage_buffer(1)

    def dispatch():
        shader.run((n + 63) // 64)
        ctx.memory_barrier()

    dispatch()
    pred = np.frombuffer(b.read(), "f").reshape(-1, 12)[:, : ref.shape[1]]
    error = np.abs(pred - ref)
    if not np.isfinite(error).all() or error.max() >= cfg["max_abs_error"]:
        raise ValueError(f"{path.stem}: GPU/CPU mismatch, max {error.max()}")
    xyz = ref.shape[1] - 8
    result = {
        "case": path.stem,
        "vertices": n,
        "staged_input_B": x.nbytes,
        "write_B": b.size,
        "xyz_abs_max": float(error[:, :xyz].max()),
        "pbr_abs_max": float(error[:, xyz:].max()),
        "gpu_ms_p50": None,
        "gpu_ms_p95": None,
        "batch_wall_ms_p50": None,
    }
    samples = []
    if not validate:
        for _ in range(cfg["warmup"]):
            dispatch()
        ctx.finish()
        for rep in range(cfg["reps"]):
            timer = ctx.query(time=True)
            start = time.perf_counter_ns()
            with timer:
                for _ in range(cfg["batch"]):
                    dispatch()
            ctx.finish()
            ms = (time.perf_counter_ns() - start) / 1e6
            ns = timer.elapsed
            if ns in (0, 4294967295) or ns < 0:
                raise RuntimeError("Invalid GL_TIME_ELAPSED result, no timing reported")
            samples.append(
                {
                    "case": path.stem,
                    "rep": rep,
                    "batch": cfg["batch"],
                    "gpu_ms_per_dispatch": ns / 1e6 / cfg["batch"],
                    "batch_wall_ms": ms,
                }
            )
        times = [r["gpu_ms_per_dispatch"] for r in samples]
        result.update(
            gpu_ms_p50=float(np.median(times)),
            gpu_ms_p95=float(np.percentile(times, 95)),
            batch_wall_ms_p50=float(np.median([r["batch_wall_ms"] for r in samples])),
        )
    a.release()
    b.release()
    return result, samples


def csv_out(dst, rows):
    with dst.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, help="gpu-inputs from a completed run")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--validate-only", action="store_true", help="Any GL 4.3 device. Never record times."
    )
    p.add_argument("--egl", action="store_true", help="For Linux reference checks")
    args = p.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.out or args.inputs.parent / ("gpu-" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    source = (HERE / "gpu/surface.comp").read_text()
    if (args.inputs / "surface.comp").read_text() != source:
        raise ValueError("Shader revision mismatch. Use the same checkout to export and measure.")
    source = (
        source.replace("#version 310 es", "#version 430 core")
        .replace("precision highp float;", "")
        .replace("precision highp int;", "")
    )
    ctx = gl.create_standalone_context(require=430, **({"backend": "egl"} if args.egl else {}))
    info = renderer_info(ctx)
    manifest = json.loads((args.inputs / "manifest.json").read_text())
    cfg = manifest["gpu"]
    if not (0 <= cfg["warmup"] <= 1000 and 1 <= cfg["batch"] <= 1024 and 1 <= cfg["reps"] <= 2000):
        raise ValueError("Invalid benchmark settings")
    info.update(
        utc=stamp,
        validation_only=args.validate_only,
        config=cfg,
        shader_sha256=hashlib.sha256(source.encode()).hexdigest(),
        scope="prepared D/F dispatch; excludes CPU setup, transfer, raster and readback",
    )
    if shutil.which("nvidia-smi"):
        rec = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if not rec.returncode:
            info["nvidia_smi"] = rec.stdout.splitlines()
    print(info)
    (out / "device.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if not info["is_nvidia"] and not args.validate_only:
        raise SystemExit(
            "No NVIDIA OpenGL context. Select the NVIDIA GPU for this Python executable in Windows Graphics settings. No timing recorded."
        )
    shader = ctx.compute_shader(source)
    rows = []
    samples = []
    if not manifest["cases"] or len(set(manifest["cases"])) != len(manifest["cases"]):
        raise ValueError("Missing or duplicate cases")
    for name in manifest["cases"]:
        if not re.fullmatch("[A-Za-z0-9_-]+", name):
            raise ValueError(name)
        row, reps = kernel(ctx, shader, args.inputs / (name + ".npz"), cfg, args.validate_only)
        print(row)
        rows.append(row)
        samples.extend(reps)
    csv_out(out / "validation.csv" if args.validate_only else out / "gpu_summary.csv", rows)
    if samples:
        csv_out(out / "gpu_samples.csv", samples)
    print("Saved", out)


if __name__ == "__main__":
    main()
