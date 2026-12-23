"""Read-only receipt routing for one published NSC18b partial run."""

from pathlib import Path
from dataclasses import dataclass
import csv
from common18 import ROOT, read, sha, require
from jobs18 import digest, receipt

ORIGINAL = "c7400a8930eb23d05f32ca5e46407ea008de0fa0"
RECORDS = "ff912ad6c1d46885e4fbb46e3b86ec06845762fe"
RECORD_DIR = ROOT / "docs/records/nsc18b/nsc18b-results-20261223-143454"
OLD_KEY = "c324f096c0ae8403459f7bca39574d646b41c9053415bf6ae7f9c5a4d5c1b3b8"
OLD_RECEIPTS = "7036a4b9b0c5af0be763300a7cf5f9d9f3d0aa81dda61201924dbef448761393"
PATCH_FILES = {
    "nsc18/" + name + ".py" for name in ["bank18", "jobs18", "run18", "publish18", "launch18", "repair18"]
}


@dataclass(frozen=True)
class Prior:
    root: Path
    key: str
    hashes: dict


def pinned(plan):
    """The repair branch descends from the published partial result."""
    protocol = read(RECORD_DIR / "protocol.json")
    require(
        protocol["key"] == OLD_KEY == digest(dict(env=protocol["env"], plan=plan))
        and protocol["plan"] == plan,
        "not the pinned NSC18b protocol",
    )
    with (RECORD_DIR / "jobs.csv").open(encoding="utf8", newline="") as f:
        jobs = list(csv.DictReader(f))
    require([j["id"] for j in plan] == [r["job"] for r in jobs], "unexpected record order")
    affected = {"ntc-check"}
    for j in plan:
        if affected.intersection(j["deps"]):
            affected.add(j["id"])
    expected = {row["job"]: row["receipt_sha"] for row in jobs if row["status"] == "DONE"}
    require(
        len(expected) == 210 and len(affected) == 75 and not affected.intersection(expected),
        "wrong NTC dependency closure",
    )
    require(
        digest([dict(job=k, receipt_sha=v) for k, v in expected.items()]) == OLD_RECEIPTS,
        "untrusted prior receipt hashes",
    )
    return protocol, expected


def compatible(old, env):
    a, b = old["env"], env
    require(a["source_commit"] == ORIGINAL, "wrong parent build")
    for name in (
        "device",
        "driver",
        "cuda",
        "python",
        "versions",
        "library",
        "cli",
        "protocol",
        "smoke",
        "inputs",
    ):
        require(a[name] == b[name], "reuse fingerprint changed: " + name)
    for files in (a, b):
        require(digest(files["files"]) == files["code_sha"], "code fingerprint mismatch")
    for name in set(a["files"]) | set(b["files"]):
        if name not in PATCH_FILES:
            require(a["files"].get(name) == b["files"].get(name), "changed dependency: " + name)
    require(not b["smoke"], "formal measurements required")


def validate_prior(prior, plan):
    """All old outcomes, including dependencies and bytes, are checked in place."""
    for j in plan:
        k = j["id"]
        if k not in prior.hashes:
            continue
        f = prior.root / k
        require(sha(f / "done.json") == prior.hashes[k], "changed parent receipt: " + k)
        receipt(prior.root, f, prior.key, [prior.hashes[d] for d in j["deps"]])


def attach(a, plan, env, publish=False):
    a.prior = None
    src = getattr(a, "reuse", None)
    if src is None:
        require("reuse" not in env, "supply --reuse with the original run")
        return
    src = src.resolve(strict=True)
    require(
        src != a.out and src not in a.out.parents and a.out not in src.parents,
        "use a separate --out, never modify or nest the partial run",
    )
    protocol, expected = pinned(plan)
    compatible(protocol, env)
    require(read(src / "identity.json") == protocol, "source must be the original 210/285 output folder")
    gate = read(src / "gate.json")
    require(gate["identity"] == OLD_KEY and gate["status"] == "GPU_PASS", "previous gate mismatch")
    verdict = read(src / "verified.json")
    require(
        verdict["manifest"] == OLD_RECEIPTS
        and verdict["identity"] == OLD_KEY
        and verdict["status"] == "PARTIAL"
        and verdict["verified"] == 210
        and verdict["planned"] == 285,
        "previous verification mismatch",
    )
    info = dict(
        result_commit=RECORDS,
        source_commit=ORIGINAL,
        identity=OLD_KEY,
        receipt_manifest=OLD_RECEIPTS,
        reused=210,
        queued=75,
    )
    if publish:
        require(env.get("reuse") == info, "missing repair provenance")
    else:
        env["reuse"] = info
    a.prior = Prior(src, OLD_KEY, expected)
    if not publish and not a.action.startswith("verify"):
        print("Checking 210 prior measurements (read only)", flush=True)
        validate_prior(a.prior, plan)
        print("Verified prior measurements. Executing the 75 NTC-dependent steps.", flush=True)
