"""Windows/Linux entry. All generated data stays under runs/ by default."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROFILES = json.loads((HERE/"profiles.json").read_text(encoding="utf8"))


def run():
    p = argparse.ArgumentParser()
    p.add_argument("profile", choices=PROFILES)
    p.add_argument("--asset", choices=["Beast", "Whirlwind-4K", "FireDragon", "WarriorGirl", "SWAT"])
    p.add_argument("--ready", type=Path, default=ROOT/"data"/"nsc13"/"ready")
    p.add_argument("--lib", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--ratio", type=float, default=.0625)
    p.add_argument("--permissive", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--modes", nargs="+")
    p.add_argument("--no-render", action="store_true")
    for k in ("steps", "batch", "coarse", "fine", "width"):
        p.add_argument("--"+k, type=int)
    a = p.parse_args()
    if a.device == "cpu" and a.profile != "smoke":
        p.error("Only smoke is a CPU profile. For explicit CPU experiments use train14.py.")
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(var, "4")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cfg = PROFILES[a.profile].copy()
    for k in ("steps", "batch", "coarse", "fine", "width", "asset"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    src = (a.ready/(cfg["asset"]+".glb")).resolve()
    if not src.is_file():
        prepare = "hero" if cfg["asset"] == "Whirlwind-4K" else cfg["asset"]
        raise FileNotFoundError(f"{src} missing. Run python experiments/nsc13/assets/prepare.py {prepare}")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (a.out or ROOT/"runs"/f"nsc14-{a.profile}-{cfg['asset']}-s{a.seed}-{stamp}").resolve()
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    import mesh14 as M
    mo = M.library(a.lib)
    getattr(mo.lib, "meshopt_simplifyWithAttributes")
    core = ["--device", a.device, "--lib", mo.path]
    train = ["train14.py", "--input", src, "--out", out, "--seed", a.seed, "--ratio", a.ratio, *core]
    for k in ("res", "coarse", "fine", "width", "steps", "batch"):
        train.extend(["--"+k, cfg[k]])
    if a.permissive:
        train.append("--permissive")
    if a.modes:
        train.extend(["--modes", *a.modes])
    batch = [train, ["check14.py", "--run", out, *core, "--all"],
             ["evaluate14.py", "--input", src, "--run", out, *core, "--samples", cfg["samples"],
              "--poses", *cfg["poses"], "--levels", *cfg["levels"]]]
    if a.device == "cuda":
        batch.append(["bench14.py", "--run", out, "--lib", mo.path])
    if not a.no_render:
        w, h = cfg["frame"]
        render = ["render14.py", "--input", src, "--run", out, *core,
                  "--width", w, "--height", h, "--views", *cfg["views"]]
        if "gallery" in cfg and not a.modes:
            render.extend(["--modes", *cfg["gallery"]])
        if "passes" in cfg:
            render.extend(["--passes", *cfg["passes"]])
        batch.extend([render, ["gate14.py", "--run", out]])
    print("Output", out, flush=True)
    manifest = dict(profile=a.profile, config=cfg, commands=batch, interpreter=sys.executable,
                    files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.iterdir()
                           if f.is_file() and f.suffix in (".py", ".json", ".html")})
    out.parent.mkdir(parents=True, exist_ok=True)
    job = out.with_name(out.name+"-job.json")
    job.write_text(json.dumps(manifest, default=str, indent=2, ensure_ascii=False), encoding="utf8")
    for task in batch:
        cmd = [sys.executable, "-u", str(HERE/task[0]), *map(str, task[1:])]
        print(subprocess.list2cmdline(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)
    shutil.copyfile(job, out/"job.json")
    print(out/"sizes.csv")
    if not a.no_render:
        print(out/"screen.csv", out/"gallery"/"index.html")


if __name__ == "__main__":
    run()
