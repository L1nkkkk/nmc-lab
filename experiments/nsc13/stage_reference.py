"""Build a disposable copy of the two historical benchmarks outside tracked paths."""

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NSC = HERE.parent / "nsc"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "nsc13-reference")
    ap.add_argument("--inputs", action="store_true", help="Fetch the historical NSC 10 inputs")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "nsc")
    ap.add_argument("--offline", action="store_true", help="Use only locally cached inputs")
    args = ap.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(HERE / "reference"):
        ap.error("Choose a fresh directory outside reference/")
    if out.exists():
        ap.error(f"Refusing to replace {out}. Use a new --out path.")
    shutil.copytree(HERE / "reference", out, ignore=shutil.ignore_patterns("__pycache__"))
    paired = out / "paired"
    # eval10.py is the paired-specific implementation. The other sources are shared.
    for name in ("common.py", "decode.py", "draw.py", "format10.py", "learn.py",
                 "raster.cpp", "rewrap.py"):
        shutil.copy2(NSC / "src" / name, paired / "src" / name)
    for name in ("surface.frag", "surface.vert"):
        (paired / "gpu").mkdir(exist_ok=True)
        shutil.copy2(NSC / "gpu" / name, paired / "gpu" / name)
    shutil.copytree(NSC / "vendor" / "meshoptimizer", paired / "vendor" / "meshoptimizer")
    if args.inputs:
        sys.path.insert(0, str(NSC))
        import assets as nsc_assets

        nsc_assets.prepare(args.cache.resolve(), paired / "inputs", args.offline)
    print("NSC 12 review:", out / "NSC12-review")
    print("Historical N/I/D comparison:", paired)
    print("See the respective README.md files. No training has been started.")


if __name__ == "__main__":
    main()
