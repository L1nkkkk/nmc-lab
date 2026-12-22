"""Prepare only the source meshes for the checks. Do not redistribute the meshes."""

import sys
from recheck import A, E, read

sys.path.insert(0, str(E.parent / "nsc"))
import assets
from fresh_inputs import fetch, NAMES
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path


def main():
    for k in (
        "BoomBox.glb",
        "Corset.glb",
        "rock_07/rock_07.gltf",
        "rock_07/rock_07.bin",
    ):
        assets.fetch(A.CACHE_NSC, k, False)
    for r in read("assets"):
        if r["split"] == "stress":
            continue
        m = A.load_asset(r["name"], offline=False)
        assert m.file_sha256[:16] == r["sha256"], m.name
        print(m.name, "verified")
    with open(Path(__file__).with_name("fresh_inputs.csv"), encoding="utf8") as f:
        expect = {r["asset"]: r["sha256"] for r in csv.DictReader(f)}
    with ThreadPoolExecutor(3) as pool:
        for r in pool.map(fetch, NAMES):
            assert r["status"] == "ok" and expect[r["asset"]] == r["sha256"], r["asset"]


if __name__ == "__main__":
    main()
