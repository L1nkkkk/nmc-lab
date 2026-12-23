"""Export machine records only. --push is explicit and only permits an isolated result ref."""

from jobs18 import *
import re, argparse, repair18
from collections import defaultdict
from types import SimpleNamespace

TABLES = {
    "views",
    "motion",
    "surface",
    "guard",
    "uv",
    "sets",
    "images",
    "ntc_check",
    "coverage",
    "search",
    "corrected",
    "rate",
    "training",
    "baseline",
}
FIELDS = {
    "B0",
    "surface",
    "reference",
    "bank",
    "cage",
    "render",
    "selection",
    "residual",
    "rebake",
    "geometry",
    "ntc",
}


def load_rows(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def export(root, dst, allow_smoke=False, reuse=None):
    source = read(root / "identity.json")
    p = read(root / "progress.json")
    require(p["status"] in ("MEASURED", "PARTIAL"), "wait for the queue to stop")
    env = source["env"]
    plan = source["plan"]
    key = source["key"]
    require(digest(dict(env=env, plan=plan)) == key, "modified plan")
    require(not env["smoke"] or allow_smoke, "CPU smoke is local only")
    a = SimpleNamespace(
        out=root,
        smoke=env["smoke"],
        profile=env["protocol"],
        eval_times=[0.137] if env["smoke"] else env["protocol"]["pose_times"],
        reps=env["protocol"]["reps"],
    )
    a.reuse = reuse
    repair18.attach(a, plan, env, publish=True)
    verify(a, plan, env, key, partial=p["status"] == "PARTIAL")
    verdict = read(root / "verified.json")
    require(verdict["verified"] == p["completed"], "count mismatch")
    tmp = defaultdict(list)
    shots = {}
    for j in plan:
        k = j["id"]
        f = job_root(a, k) / k
        status = p["jobs"][k]
        require(j["op"] in FIELDS, "unexpected job type")
        state = dict(job=k, op=j["op"], status=status, dependencies="|".join(j["deps"]))
        state["origin_commit"] = repair18.ORIGINAL if inherited(a, k) else env["source_commit"]
        state["reused"] = int(inherited(a, k))
        if status != "DONE":
            if status == "FAILED" and (f / "error.json").exists():
                err = read(f / "error.json")
                state.update(failure_type=err["type"], file=Path(err["file"]).name, line=int(err["line"]))
            tmp["jobs"].append(state)
            continue
        record = read(f / "done.json")
        state.update(
            elapsed_s=record["elapsed_s"], finished=record["finished"], receipt_sha=sha(f / "done.json")
        )
        tmp["jobs"].append(state)
        tmp["measurements"].append(dict(job=k, stage=j["op"], **record["value"]))
        for item in sorted(TABLES):
            csvpath = f / (item + ".csv")
            if csvpath.name in record["outputs"]:
                tmp[item].extend(dict(job=k, **row) for row in load_rows(csvpath))
        if j["op"] in ("render", "reference"):
            times = read(f / "draw.json")["raw_ms"]
            tmp["draws"].extend(dict(job=k, sample=i, draw_ms=t) for i, t in enumerate(times))
        if j["op"] == "reference":
            shots[k] = read(f / "cameras.json")
    if a.prior:
        old = repair18.RECORD_DIR / "telemetry.csv"
        require(
            sha(old) == read(repair18.RECORD_DIR / "manifest.json")["files"]["telemetry.csv"]["sha256"],
            "published telemetry changed",
        )
        tmp["telemetry"].extend(dict(run="prior", **r) for r in load_rows(old))
    if (root / "gpu.csv").exists():
        # No host identifiers, local paths or unrestricted command output.
        for r in load_rows(root / "gpu.csv"):
            if r.get("job") not in p["jobs"] and r.get("job") not in ("", "setup"):
                continue
            keys = ("gpu_pct", "mem_ctl_pct", "used_MiB", "watts", "clock_MHz", "temp_C")
            if not all(re.fullmatch(r"[0-9.]+|\[?N/A\]?", r.get(k) or "") for k in keys):
                continue
            tmp["telemetry"].append(dict(run="current", **{k: r[k] for k in ["utc", "job", *keys]}))
    require(not dst.exists() or not any(dst.iterdir()), "refusing to overwrite export")
    dst.mkdir(exist_ok=True, parents=True)
    for keyname, rows in tmp.items():
        if rows:
            dump(dst / (keyname + ".csv"), rows)
    save(dst / "cameras.json", shots)
    save(dst / "protocol.json", source)
    save(
        dst / "verification.json",
        dict(**verdict, gate=read(root / "gate.json"), gpu_samples=len(tmp["telemetry"])),
    )
    files = sorted(dst.iterdir())
    for file in files:
        file.write_bytes(file.read_bytes().replace(b"\r\n", b"\n"))
        require(
            file.suffix in (".csv", ".json") and not file.is_symlink() and file.stat().st_size < 40_000_000,
            "invalid record",
        )
        content = file.read_text(encoding="utf8")
        require(
            not re.search(
                r"(?i)([A-Z]:[\\/]|/home/|/workspace/|ghp_|github_pat_|BEGIN PRIVATE KEY|/Users/)", content
            ),
            "private text in " + file.name,
        )
    save(
        dst / "manifest.json",
        dict(
            status=verdict["status"],
            source=env["source_commit"],
            files={p.name: dict(sha256=sha(p), size=p.stat().st_size) for p in files},
        ),
    )
    return verdict


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--push", action="store_true")
    p.add_argument("--reuse", type=Path)
    p.add_argument("--local", type=Path)
    p.add_argument("--allow-partial", action="store_true")
    a = p.parse_args()
    require(bool(a.local) != a.push, "choose --local folder OR --push")
    root = a.out.resolve()
    with exclusive(root):
        src = read(root / "identity.json")["env"]
        require(
            a.allow_partial or read(root / "progress.json")["status"] == "MEASURED",
            "use --allow-partial for an incomplete record",
        )
        if a.local:
            print(export(root, a.local.resolve(), True, a.reuse))
            return
        require(not src["smoke"] and src["device"].lower().endswith("5060 ti"), "refuse nonformal push")
        require(git("rev-parse", "HEAD") == src["source_commit"], "wrong source checkout")
        require(not git("branch", "--show-current"), "use isolated detached worktree")
        require(not git("status", "--porcelain"), "worktree has unrelated changes")
        for url in [git("remote", "get-url", "origin"), git("remote", "get-url", "--push", "origin")]:
            require(
                re.fullmatch(
                    r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)L1nkkkk/nmc-lab(?:\.git)?",
                    url,
                    re.I,
                ),
                "wrong origin",
            )
        runid = "nsc18b-results-" + time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        rel = "docs/records/nsc18b/" + runid
        branch = "refs/heads/" + runid
        require(not git("ls-remote", "--heads", "origin", branch), "existing branch")
        dest = ROOT / rel
        if "reuse" in src:
            require(read(root / "progress.json")["completed"] > 210, "no new data to publish")
        v = export(root, dest, reuse=a.reuse)
        files = [rel + "/" + p.name for p in sorted(dest.iterdir())]
        git("add", "--", *files)
        require(
            set(git("diff", "--cached", "--name-only").splitlines()) == set(files),
            "unexpected staged paths",
        )
        git(
            "commit",
            "-m",
            "NSC18b " + v["status"] + " measurements " + str(v["verified"]) + "/" + str(v["planned"]),
            "--",
            *files,
        )
        head = git("rev-parse", "HEAD")
        for filename in files:
            data = subprocess.check_output(["git", "-C", str(ROOT), "show", "HEAD:" + filename])
            require(data == (ROOT / filename).read_bytes(), "checkout normalization changed bytes")
        print("RETRY IF NEEDED: git push origin HEAD:" + branch, flush=True)
        git("push", "origin", "HEAD:" + branch)
        remote = git("ls-remote", "--heads", "origin", branch).split()
        require(remote and head == remote[0], "remote SHA mismatch")
        print(v["status"], v["verified"], v["planned"], runid, head)
        print("https://github.com/L1nkkkk/nmc-lab/tree/" + head + "/" + rel)


if __name__ == "__main__":
    main()
