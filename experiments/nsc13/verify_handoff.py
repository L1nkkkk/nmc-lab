"""Offline, standard-library checks for a fresh NSC 13 checkout (Python 3.11+)."""

import csv
import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
PAIRED = HERE / "reference" / "paired"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def main():
    expected = json.loads((HERE / "checksums.json").read_text(encoding="utf-8"))
    bad = []
    for name, digest in expected.items():
        p = HERE / name
        if not p.is_file() or sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            bad.append(name)
    if bad:
        raise SystemExit("Missing or changed handoff files:\n" + "\n".join(bad))
    for name in ("nsc/src/format10.py", "nsc/src/learn.py", "nsc/assets.py",
                 "nsc/vendor/meshoptimizer/LICENSE.md", "nsc12/cli.py"):
        if not (HERE.parent / name).is_file():
            raise SystemExit(f"Missing experiments/{name}. Use the full nmc-lab checkout.")
    sources = json.loads((ASSETS / "sources.json").read_text(encoding="utf-8"))
    stats = {r["id"]: r for r in rows(ASSETS / "checked.csv")}
    if set(stats) != (set(sources) - {"Whirlwind4k"}) | {"Whirlwind-4K"}:
        raise SystemExit("The asset list and the recorded validation set differ.")
    fields = ("vertices", "triangles", "slots_4k", "joints", "anim_clips")
    if tuple(int(stats["Whirlwind-4K"][k]) for k in fields) != (109517, 173371, 9, 71, 1):
        raise SystemExit("Unexpected Whirlwind reference metadata.")
    count = sum(1 for _ in rows(PAIRED / "all.csv"))
    views = sum(1 for _ in rows(PAIRED / "views.csv"))
    if (count, views) != (960, 9600):
        raise SystemExit("Incomplete paired baseline tables.")
    size = sum(f["bytes"] for k in ("Whirlwind", "Whirlwind4k") for f in sources[k]["files"])
    print(f"OK: {len(expected)} files, {len(sources)-1} models, {count} candidates, {views} views.")
    print(f"Whirlwind sources if uncached: {size:,} bytes.")
    print("Read experiments/nsc13/NSC13-AGENT.md next. No downloads or training started.")


if __name__ == "__main__":
    main()
