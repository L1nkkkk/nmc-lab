"""Pinned public inputs. Keep original downloads and derived tensors outside Git."""

import csv
import hashlib
import json
import shutil
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHEETS = ("metal_plate_02", "brick_wall_003", "fabric_leather_01")
SOURCE = json.loads((HERE / "config/sources.json").read_text())
with (HERE / "reference/inputs.csv").open() as f:
    EXPECT = {r["path"].removeprefix("inputs/"): r for r in csv.DictReader(f)}


def check(path, entry):
    if (
        path.stat().st_size != int(entry["size"])
        or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]
    ):
        raise ValueError(f"Unexpected input {path}. Check its source. No file was replaced.")


def fetch(cache, key, offline):
    info = SOURCE[key]
    dst = cache / key
    if dst.exists():
        check(dst, info)
        return
    if offline:
        raise FileNotFoundError(f"Offline mode, missing {dst}")
    dst.parent.mkdir(exist_ok=True, parents=True)
    request = urllib.request.Request(
        info["url"], headers={"User-Agent": "NMC-Lab-NSC/1.0 (research)"}
    )
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
                p = Path(tmp) / "download"
                with urllib.request.urlopen(request, timeout=75) as response, p.open("wb") as f:
                    shutil.copyfileobj(response, f)
                check(p, info)
                p.replace(dst)
            return
        except OSError as err:
            if attempt == 2:
                raise RuntimeError(f"Cannot download {key} from {info['url']}") from err
            time.sleep(2**attempt)


def sheet(cache, name):
    """NSC04 preprocessing of four Poly Haven 1K maps, in the original channel order."""
    import numpy as np
    from PIL import Image

    def read(part):
        with Image.open(cache / "source" / f"{name}_{part}.png") as img:
            a = np.array(img)
        if a.ndim == 2:
            a = a[..., None]
        return a.astype("f") / np.iinfo(a.dtype).max

    def mean(a):
        return a.reshape(256, 4, 256, 4, -1).mean((1, 3))

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    h = (mean(read("Displacement")[:, :, :1]) - 0.5) * 0.05
    rgb = mean(read("Diffuse")[:, :, :3])
    n = unit(mean(read("nor_gl")[:, :, :3] * 2 - 1))
    enc = unit(n[..., :2]) * np.sqrt(np.clip((1 - n[..., 2:3]) * 0.5, 0, 1))
    arm = mean(read("arm")[:, :, :3])
    x = np.concatenate([h, rgb, enc, arm[:, :, [1, 0, 2]]], axis=2).astype("f")
    if x.shape != (256, 256, 9):
        raise ValueError(name)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        out = Path(temp) / (name + ".npz")
        np.savez(out, x=x, frame=np.zeros(6, "f"))
        check(out, EXPECT[out.name])
        out.replace(cache / out.name)


def prepare(cache, dest, offline=False):
    cache.mkdir(exist_ok=True, parents=True)
    todo = [s for s in SHEETS if not (cache / (s + ".npz")).exists()]
    wanted = [
        k
        for k in SOURCE
        if not k.startswith("source/") or any(k.startswith("source/" + s + "_") for s in todo)
    ]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda name: fetch(cache, name, offline), wanted))
    for s in todo:
        sheet(cache, s)
    for name, entry in EXPECT.items():
        check(cache / name, entry)
        p = dest / name
        p.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(cache / name, p)
