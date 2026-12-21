"""Verify every local NSC11 file in a fresh, network-free and torch-free process."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from blocks import MODES, decode


def check(root):
    info = json.loads((root / "environment.json").read_text())
    config = info["config"]
    if info["status"] != "complete":
        raise ValueError("Unfinished run")
    names = [*MODES, "exhaustive", "heuristic", *[f"mlp{s}" for s in config["seeds"]]]
    with (root / "selector.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    pairs = {(a, b): {} for a in config["assets"] for b in config["block_sizes"]}
    targets = {}
    for row in rows:
        n, size, algorithm = row["asset"], int(row["block"]), row["algorithm"]
        group = pairs[n, size]
        if algorithm not in names or algorithm in group:
            raise ValueError("Unknown or duplicate algorithm")
        path = root / f"{n}-{size}-{algorithm}.ns11"
        raw = path.read_bytes()
        if len(raw) != int(row["stream_B"]) or hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"File changed: {path}")
        q, s = decode(raw)
        target = hashlib.sha256(s.tobytes() + q.tobytes()).hexdigest()
        if targets.setdefault(n, target) != target or len(q) != int(row["vertices"]):
            raise ValueError(f"Quantized target differs: {path}")
        group[algorithm] = len(raw)
    for pair, values in pairs.items():
        if set(values) != set(names) or values["exhaustive"] != min(values.values()):
            raise ValueError(f"Missing case or broken exhaustive bound: {pair}")
        fixed = min(values[mode] for mode in MODES)
        oracle = values["exhaustive"]
        print(
            *pair,
            "best fixed",
            fixed,
            "exhaustive",
            oracle,
            "max saving %.3f%%" % (100 * (fixed - oracle) / fixed),
        )
    if len(rows) != info["streams"]:
        raise ValueError("Inventory mismatch")
    print(
        "Independently decoded",
        len(rows),
        "streams. Quantized positions and scales match across modes.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    check(parser.parse_args().root)
