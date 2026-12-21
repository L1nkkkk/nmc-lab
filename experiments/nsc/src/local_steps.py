"""Small offline run and export of real D/F kernel inputs to a separate desktop."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np


def train():
    from learn import write

    for mode in ["T", "L", "D", "F"]:
        write("wave", mode, 1, 17)


def export(profile):
    from gpu_test import specimens

    assets = ["wave"] if profile == "smoke" else ["rock", "plate"]
    if profile == "review":
        from learn import write

        for name in assets:
            src = Path(f"files/{name}-D-1-17.s10")
            shutil.copy2(src, Path("streams") / src.name)
            write(name, "F", 1, 17)
    dest = Path("gpu-inputs")
    dest.mkdir()
    cases = []
    for n in assets:
        for mode in ["D", "F"]:
            for (x, ref), level in specimens(n, mode, 1):
                key = f"{n}-{mode}-1-17-l{level}"
                np.savez(dest / (key + ".npz"), stream=x, reference=ref)
                cases.append(key)
    assert len(cases) == 3 * len(assets)
    config = json.loads(Path("config/experiment.json").read_text())
    (dest / "manifest.json").write_text(
        json.dumps({"cases": cases, "gpu": config["gpu"]}, indent=2)
    )
    shutil.copyfile("gpu/surface.comp", dest / "surface.comp")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "export":
        export(sys.argv[2])
