"""Audit a real run and replay a selected stream from a temporary working directory."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import mesh14 as M
import codec14 as C
from network14 import CONTROLS, SHARED


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--lib", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    mo = M.library(a.lib)
    run = a.run.resolve()
    info = json.loads((run/"run.json").read_text(encoding="utf8"))
    with (run/"sizes.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    modes = list(info["args"]["modes"])
    if "sep" in modes:
        modes += list(CONTROLS)
    require(sorted(modes) == sorted(r["variant"] for r in rows), "Missing candidates")
    key = "joint" if "joint" in modes else modes[0]
    log, seen = [], {}
    for row in rows:
        kind = row["variant"]
        path = run/(kind+".n14")
        size = sum(int(row[k] or 0) for k in ("base", "net", "meta", "header", "disp", "aux", "rig"))
        require(size == int(row["bytes"]) == path.stat().st_size, "Size mismatch")
        meta, arrays = C.unpack(path)
        require(meta["net"]["mode"] == kind, "Wrong variant")
        require(set(arrays) == {"rig", "aux", "base", "net"} |
                ({"disp"} if kind == "disp8" else set()), "Unexpected stream section")
        # Compare the actual payload bytes, not nominal allocation.
        with path.open("rb") as f:
            f.seek(len(C.MAGIC))
            n = int.from_bytes(f.read(4), "little")
            hashes = {k: h for k, _, h in json.loads(f.read(n))}
        if kind != "full":
            require(hashes["base"] == info["base_sha256"], "Different carrier")
        seen[kind] = hashes
        if kind not in CONTROLS:
            probes = json.loads((run/(kind+"-training.json")).read_text(encoding="utf8"))["probes"]
            active = lambda k: any(float(r[k]) > 0 for r in probes)
            require(active("low_from_geo") == (kind in SHARED), "Incorrect geometry gradient")
            require(active("low_from_mat") == (kind != "stop"), "Incorrect material gradient")
            require(active("photo_to_geo") == (kind == "coupled"), "Incorrect proxy gradient")
        del arrays
        if kind != key and not a.all:
            continue
        with tempfile.TemporaryDirectory() as d:
            temp = Path(d)
            single = temp/"asset.n14"
            shutil.copyfile(path, single)
            params = [sys.executable, str(Path(C.__file__).resolve()), str(single),
                      "--lib", str(mo.path), "--device", a.device]
            result = subprocess.run(params, cwd=temp, check=True, capture_output=True, text=True)
            stat = json.loads(result.stdout.strip().splitlines()[-1])
            expected = info["ref_faces"] if kind == "full" else info["lod_faces"][2]
            require(stat["faces"] == expected, "Unexpected decoded topology")
            require((stat["moved"] > 0) == (kind not in ("flat", "full")), "No real displacement")
            if kind == key:
                data = single.read_bytes()
                for corrupt in (data[:-1], data[:-1]+bytes([data[-1] ^ 1])):
                    single.write_bytes(corrupt)
                    try:
                        C.unpack(single)
                    except ValueError:
                        pass
                    else:
                        raise RuntimeError("Corrupted archive was accepted")
            log.append(stat)
    for k in ("aux", "rig"):
        require(len({v[k] for v in seen.values()}) == 1, "Common side data changed")
    if "sep" in modes:
        require(len({seen[k]["net"] for k in CONTROLS}) == 1, "Control materials differ")
        sep = C.unpack(run/"sep.n14")[1]["net"]
        control = C.unpack(run/"flat.n14")[1]["net"]
        require(set(control) == {k for k in sep if not k.startswith("geo")} and
                all(np.array_equal(v, sep[k]) for k, v in control.items()), "Control differs from sep")
    report = dict(checked=len(rows), clean_process=log, corruption_rejected=True, sections=seen,
                  decoder_sha256=hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest())
    (run/"audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Checked", len(rows), "archives. Fresh child processes:", len(log))


if __name__ == "__main__":
    main()
