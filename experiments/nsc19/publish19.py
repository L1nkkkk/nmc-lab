"""Whitelist export to a NEW results ref. Leave the worktree, HEAD and real index alone."""

from protocol19 import P, ROOT, plan, load, put, need, sha, table, rows, digest
from run19 import git, verify, directory, lock, stage_dir
from datetime import datetime, timezone
from pathlib import Path
import os, re, subprocess, tempfile, argparse
from collections import defaultdict


def export(root, dst, record, identity):
    dst.mkdir(parents=True, exist_ok=True)
    state = load(root / "progress.json")["jobs"]
    tables = defaultdict(list)
    seen = set()
    for job in plan():
        key = job["key"]
        tables["jobs"].append(dict(**job, status=state[key]))
        if state[key] != "DONE":
            continue
        d = directory(root, job, False)
        audit = load(d / "audit.json")
        fit = load(d / "fit.json")
        row = dict(job)
        for k in (
            "package_B",
            "mesh_B",
            "aux_B",
            "material_B",
            "bc7_B",
            "heads_B",
            "predictor_B",
            "rig_B",
            "header_meta_B",
            "torch_peak_B",
            "sha",
            "groups",
        ):
            row[k] = fit[k]
        row.update(
            fit_s=sum(v["seconds"] for v in fit["stats"]) if job["arm"] != "BC" else 0.0,
            encoder_s=sum(v["bc7_s"] for v in fit["stats"]) if job["arm"] != "BC" else 0.0,
            resumed=int(any(v["initial"] for v in fit["stats"])),
            receipt=sha(d / "done.receipt.json"),
            grid_sizes=" ".join("%dx%d" % tuple(dim) for dim in fit["dims"]),
        )
        for k in (
            "source_F",
            "base_F",
            "draw_F",
            "high_roi_db",
            "high_edge",
            "high_iou",
            "p99",
            "angle",
            "high_gate",
            "motion_ok",
            "decode_s",
            "upload_s",
            "shader_max",
            "gpu_high_p50_ms",
            "gpu_high_p95_ms",
        ):
            row[k] = audit[k]
        stage = stage_dir(root, job)
        row["effective_cap"] = load(stage / "model.json")["cap"] if job["arm"] != "H" else 1.0
        tables["summary"].append(row)
        for name in (
            "views",
            "timing",
            "temporal",
            "switch",
            "surface",
            "motion",
            "parity",
            "curve0",
            "curve1",
            "uv0",
            "uv1",
        ):
            f = d / (name + ".csv")
            if name in ("switch", "motion", "temporal") and job["arm"] == "H":
                continue
            if name in ("curve1", "uv1") and job["arm"] != "S":
                continue
            for x in rows(f):
                tables[name].append(dict(key=key, **x))
        if job["arm"] in ("B", "S"):
            for k in ["low", "high"] if job["arm"] == "S" else ["low"]:
                if (stage, k) not in seen:
                    seen.add((stage, k))
                    for x in rows(stage / k / "rebake.csv"):
                        tables["rebake"].append(dict(asset=job["asset"], cage=job["cap"], level=k, **x))
        if job["asset"] not in seen:
            seen.add(job["asset"])
            for k, c in load(root / "ref" / job["asset"] / "cameras.json").items():
                tables["cameras"].append(
                    dict(
                        asset=job["asset"],
                        view=k,
                        eye=str(c["eye"]),
                        target=str(c["target"]),
                        fov=c["fov"],
                        light=c["light"],
                        box=str(c["box"]),
                    )
                )
    need(len(tables["summary"]) == record["verified"] > 0, "nothing verified")
    if (root / "gpu.csv").exists():
        data = rows(root / "gpu.csv")
        if data:
            need(
                all(len(v) == 7 and all(float(i) == float(i) for i in v.values()) for v in data), "telemetry"
            )
            tables["gpu"] = data
    files = []
    for key, data in tables.items():
        p = dst / (key + ".csv")
        table(p, data)
        files.append(p)
    put(dst / "run.json", dict(verified=record, environment=identity["env"]))
    files.append(dst / "run.json")
    for f in files:
        content = f.read_text(encoding="utf8")
        need(
            not re.search(
                r"(?i)([a-z]:[\\/]|/workspace/|/home/|/Users/|ghp_|github_pat_|BEGIN PRIVATE KEY)", content
            ),
            "sensitive export " + f.name,
        )
        need(f.stat().st_size < 30 * 1024**2, "unexpected size")
    put(
        dst / "manifest.json",
        dict(
            identity=identity["identity"],
            source=identity["env"]["commit"],
            files={p.name: dict(bytes=p.stat().st_size, sha=sha(p)) for p in files},
        ),
    )
    return files + [dst / "manifest.json"]


def checked_remote():
    for args in [(), ("--push",)]:
        urls = git("remote", "get-url", *args, "--all", "origin").splitlines()
        need(
            len(urls) == 1
            and re.fullmatch(
                r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)L1nkkkk/nmc-lab(?:\.git)?",
                urls[0],
                re.I,
            ),
            "verify origin",
        )
    need(not git("branch", "--show-current") and not git("status", "--porcelain"), "need clean detached HEAD")


def new_commit(root, branch, files, parent):
    prefix = "docs/records/nsc19/" + branch + "/"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))

        def run(*args, data=None):
            return (
                subprocess.check_output(["git", "-C", str(ROOT), *args], input=data, env=env).decode().strip()
            )

        run("read-tree", parent)
        for file in files:
            oid = run("hash-object", "-w", "--stdin", data=file.read_bytes())
            run("update-index", "--add", "--cacheinfo", "100644", oid, prefix + file.name)
        tree = run("write-tree")
        commit = run("commit-tree", tree, "-p", parent, "-m", "NSC 19 measured records " + branch)
    need(
        set(git("diff", "--name-only", parent, commit).splitlines()) == {prefix + f.name for f in files},
        "unexpected paths",
    )
    for file in files:
        content = subprocess.check_output(["git", "-C", str(ROOT), "show", commit + ":" + prefix + file.name])
        need(content == file.read_bytes(), "commit mismatch")
    return commit


def publish(root, push, partial):
    identity = load(root / "identity.json")
    need(
        digest(identity["env"]) == identity["identity"] and identity["env"]["protocol"] == P,
        "identity mismatch",
    )
    parent = identity["env"]["commit"]
    need(git("rev-parse", "HEAD") == parent, "wrong commit")
    result = verify(root, identity["identity"])
    need(result == load(root / "verified.json"), "run verify first")
    need(result["status"] == "COMPLETE" or (partial and result["verified"] > 0), "require --allow-partial")
    files = export(root, root / "public", result, identity)
    print("Verified", result, flush=True)
    if not push:
        return
    checked_remote()
    token = sha(root / "public" / "manifest.json")
    receipt = root / ("push-" + token + ".json")
    if receipt.exists():
        saved = load(receipt)
        branch, commit = saved["branch"], saved["commit"]
        need(
            re.fullmatch(r"nsc19-results-\d{8}-\d{6}-[a-f0-9]{8}", branch)
            and re.fullmatch("[a-f0-9]{40}", commit),
            "invalid retry",
        )
        need(git("rev-parse", commit + "^") == parent, "parent mismatch")
        prefix = "docs/records/nsc19/" + branch + "/"
        need(
            set(git("diff", "--name-only", parent, commit).splitlines()) == {prefix + f.name for f in files},
            "retry file set",
        )
        for f in files:
            need(
                subprocess.check_output(["git", "-C", str(ROOT), "show", commit + ":" + prefix + f.name])
                == f.read_bytes(),
                "retry bytes",
            )
    else:
        branch = "nsc19-results-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + token[:8]
        need(not git("ls-remote", "--heads", "origin", branch), "branch exists")
        commit = new_commit(root, branch, files, parent)
        git("update-ref", "refs/heads/" + branch, commit, "0" * 40)
        put(receipt, dict(branch=branch, commit=commit))
    ref = "refs/heads/" + branch
    print(branch, commit, flush=True)
    now = git("ls-remote", "--heads", "origin", ref).split()
    if not now:
        git("push", "origin", commit + ":" + ref)
    need(git("ls-remote", "--heads", "origin", ref).split() == [commit, ref], "remote mismatch")
    print("https://github.com/L1nkkkk/nmc-lab/tree/" + commit + "/docs/records/nsc19/" + branch)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "19")
    p.add_argument("--push", action="store_true")
    p.add_argument("--allow-partial", action="store_true")
    a = p.parse_args()
    need(a.out.resolve().is_relative_to(ROOT / "runs"), "use runs/")
    with lock(a.out):
        publish(a.out.resolve(), a.push, a.allow_partial)
