"""Windows entry. One process, no persistent changes to the host or any older run."""

import argparse, sys, os, subprocess, hashlib, zipfile, shutil, urllib.request
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
URL = "https://github.com/NVIDIA-RTX/RTXNTC/releases/download/v0.10.1-beta/RTXNTC_windows_x64_v0.10.1b.zip"
SHA = "ce87104df62184fd035b4b56fe6ffea870faf82da86295ec5ee6b1909aed9eed"


def obtain(cache):
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "vendor.zip"
    if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        temp = cache / ("vendor-" + str(os.getpid()) + ".partial")
        with urllib.request.urlopen(URL, timeout=90) as response, temp.open("wb") as f:
            shutil.copyfileobj(response, f)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != SHA:
            raise RuntimeError("RTXNTC release checksum mismatch")
        temp.replace(archive)
    out = cache / ("bin-" + str(time.time_ns()))
    with zipfile.ZipFile(archive) as z:
        z.extractall(out)
    files = list(out.rglob("ntc-cli.exe"))
    if len(files) != 1:
        raise RuntimeError("ambiguous CLI, use --ntc")
    return files[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--ready", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "18b")
    p.add_argument("--ntc", type=Path)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--fetch-ntc", action="store_true")
    p.add_argument("--background", action="store_true")
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--verify", action="store_true")
    stage.add_argument("--check", action="store_true")
    a = p.parse_args()
    cache = ROOT / "runs" / "vendor18"
    if a.ntc is not None and not a.ntc.is_file():
        raise FileNotFoundError(a.ntc)
    # A resumed partial run retains the original CLI fingerprint, even when a later download works.
    if a.ntc is None and a.fetch_ntc:
        try:
            a.ntc = obtain(cache)
        except Exception as e:
            print("Official CLI unavailable:", type(e).__name__, str(e), flush=True)
    args = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("run18.py")),
        "verify" if a.verify else ("check" if a.check else "all"),
        "--lib",
        str(a.lib.resolve(strict=True)),
        "--ready",
        str(a.ready.resolve(strict=True)),
        "--out",
        str(a.out.resolve()),
    ]
    if a.ntc:
        args += ["--ntc", str(a.ntc.resolve())]
    if a.reuse:
        args += ["--reuse", str(a.reuse.resolve(strict=True))]
    if not a.background:
        return subprocess.call(args, cwd=ROOT)
    directory = ROOT / "runs" / "logs18"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (str(time.time_ns()) + ".log")
    flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if os.name == "nt" else 0
    with path.open("wb") as f:
        child = subprocess.Popen(
            args,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            creationflags=flags,
            start_new_session=os.name != "nt",
        )
    print("PID", child.pid, "log", path, "output", a.out.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
