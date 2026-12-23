"""Locked treatment design. Importable without torch/CUDA."""

import json, hashlib, os, sys, csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "nsc18"))


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return Path(p).read_text(encoding="utf-8-sig")


def load(p):
    return json.loads(read(p))


def blob(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(obj):
    return hashlib.sha256(blob(obj)).hexdigest()


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".new")
    tmp.write_bytes(blob(data))
    os.replace(tmp, path)


def table(path, rows):
    need(rows, "empty " + path.name)
    tmp = path.with_suffix(".new")
    with tmp.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        for item in rows:
            need(item.keys() == rows[0].keys(), "unstable schema")
            blob(item)
            out.writerow(item)
    os.replace(tmp, path)


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


P = load(HERE / "profile.json")


def config(pilot=False):
    if not pilot:
        return P.copy()
    return dict(
        P, warm=1, steps=4, refit=2, rays=384, texels=1024, refresh=2, checkpoint=3, log_every=1, samples=2048
    )


def plan():
    result = []

    def add(asset, arm, cap, rate, seed):
        key = f"{asset}-{int(1000 * cap)}-{rate}-{seed}-{arm}"
        result.append(dict(key=key, asset=asset, arm=arm, cap=cap, rate=rate, seed=seed))

    for asset in P["assets"]:
        cap = P["caps"][0 if asset in P["dev"] else 1]
        rate = P["primary_grid"]
        for arm in P["arms"]:
            add(asset, arm, cap, rate, P["seeds"][0])
        if asset in P["dev"]:
            for arm in ("D", "E", "F"):
                add(asset, arm, cap, rate, P["seeds"][1])
            for arm in ("D", "E"):
                add(asset, arm, cap, P["small_grid"], P["seeds"][0])
                add(asset, arm, 0.25, rate, P["seeds"][0])
    return result


def pilot_plan():
    return [
        j
        for j in plan()
        if j["asset"] in P["dev"]
        and j["cap"] == 0.125
        and j["seed"] == 1901
        and j["rate"] == P["primary_grid"]
        and (j["arm"] in ("D", "E", "F") or (j["asset"] == "Beast" and j["arm"] in ("B", "BC", "S", "H")))
    ]


def check_plan():
    jobs = plan()
    need(len(jobs) == len({j["key"] for j in jobs}) == 59, "plan")
    need(len(pilot_plan()) == 10, "pilot count")
    for j in jobs:
        if j["arm"] == "E":
            need(dict(j, arm="D", key=j["key"][:-1] + "D") in jobs, "missing causal control")
    need(not set(P["train_poses"]) & set(P["test_poses"] + [0.25, 0.423]), "pose leak")
    return dict(
        jobs=len(jobs), pilot=len(pilot_plan()), pairs=sum(j["arm"] == "E" for j in jobs), plan=digest(jobs)
    )
