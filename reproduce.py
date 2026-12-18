"""Run NMC Lab's offline CPU experiments. All optional assets must already exist locally."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
FIDELITY = ROOT / "benchmarks" / "fidelity"


def run(*args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bunny", type=Path, help="Original Stanford bun_zipper.ply")
    cli.add_argument("--ngf", type=Path, help="Directory containing the 5 pinned NGF .bin files")
    cli.add_argument(
        "--out", type=Path, help="New directory. Default is a fresh directory in runs/"
    )
    args = cli.parse_args()
    if args.bunny and not args.bunny.is_file():
        cli.error(f"No Bunny file at {args.bunny}")
    if args.ngf and not args.ngf.is_dir():
        cli.error(f"No NGF directory at {args.ngf}")
    if args.out:
        out = args.out.resolve()
        if out.exists():
            cli.error("Output already exists. Choose a new directory to preserve past results.")
        out.mkdir(parents=True)
    else:
        (ROOT / "runs").mkdir(exist_ok=True)
        out = Path(mkdtemp(prefix="cpu-", dir=ROOT / "runs"))

    print(f"Results directory {out}", flush=True)
    run("-m", "unittest", "discover", "-s", FIDELITY, "-q")
    optional = ["--bunny", args.bunny.resolve()] if args.bunny else []
    run(FIDELITY / "pilot.py", *optional, "--out", out)
    run(FIDELITY / "views.py", *optional, "--out", out / "views.csv")
    run(FIDELITY / "bounds.py", "--out", out / "brackets.json")
    run(FIDELITY / "summarize.py", out)
    if args.bunny:
        with (out / "position_rates.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["case", "bits_per_axis", "position_stream_bytes"])
            for bits in (8, 10, 12, 14, 16):
                case = f"bunny_Q{bits:02}"
                folder = out / case
                run(
                    FIDELITY / "qpos.py", args.bunny.resolve(), "--out", folder, "--bits", str(bits)
                )
                writer.writerow([case, bits, (folder / "positions.qpos").stat().st_size])
    if args.ngf:
        run(
            ROOT / "experiments" / "ngf-audit" / "ngf_audit.py",
            args.ngf.resolve(),
            "--out",
            out / "ngf",
        )
    print(f"See {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
