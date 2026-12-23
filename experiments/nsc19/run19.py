"""Single-writer local queue. Never optimizes on the cloud or falls back to CPU."""

import argparse, contextlib, os, platform, shutil, subprocess, sys, time, threading, json
from pathlib import Path
from protocol19 import HERE, ROOT, P, check_plan, config, digest, load, need, plan, pilot_plan, put, rows, sha


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


@contextlib.contextmanager
def lock(root, name="queue"):
    root.mkdir(exist_ok=True, parents=True)
    with (root / (name + ".lock")).open("a+b") as fp:
        fp.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def identify(a):
    from importlib.metadata import version
    import torch
    import geo18 as G

    need(not sys.flags.optimize, "disable python -O")
    need(not git("status", "--porcelain"), "worktree not clean")
    need(not git("branch", "--show-current"), "use a detached worktree")
    need(torch.cuda.is_available(), "CUDA required")
    card = torch.cuda.get_device_properties(0)
    need("5060 ti" in card.name.lower() and card.total_memory > 14 * 1024**3, "expected RTX 5060 Ti 16 GB")
    need(a.out.is_relative_to(ROOT / "runs"), "output must be in this worktree under runs/")
    if a.action != "verify":
        need(shutil.disk_usage(a.out).free > 10 * 1024**3, "less than 10 GiB free")
    drv = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        )
        .strip()
        .splitlines()[0]
    )
    sources = {}
    for k in P["assets"]:
        G.check_source(a.ready, k)
        sources[k] = load(HERE.parent / "nsc13" / "assets" / "checked-binary.json")[k + ".glb"]["sha256"]
    versions = {
        k: version(k)
        for k in [
            "numpy",
            "scipy",
            "torch",
            "libigl",
            "moderngl",
            "ispc_texcomp",
            "texture2ddecoder",
            "Pillow",
            "zstandard",
        ]
    }
    info = dict(
        commit=git("rev-parse", "HEAD"),
        gpu=card.name,
        capability=list(torch.cuda.get_device_capability(0)),
        device_B=card.total_memory,
        driver=drv,
        cuda=torch.version.cuda,
        python=platform.python_version(),
        deps=versions,
        assets=sources,
        lib=sha(a.lib),
        protocol=P,
        design=check_plan(),
    )
    obj = dict(identity=digest(info), env=info)
    p = a.out / "identity.json"
    if p.exists():
        need(load(p) == obj, "input, source, environment or protocol changed. Use a new output directory.")
    else:
        put(p, obj)
    return obj


def stage_key(job):
    return job["asset"] + "-" + str(int(job["cap"] * 1000))


def directory(root, job, pilot):
    return root / ("pilot" if pilot else "jobs") / job["key"]


def stage_dir(root, job):
    return root / "stages" / stage_key(job)


def worker(a):
    from train19 import prepare, rebake, train
    from judge19 import audit, reference
    import geo18 as G

    j = next(q for q in plan() if q["key"] == a.job)
    token = load(a.out / "identity.json")["identity"]
    dev = "cuda"
    src = G.GS.load_glb_scene(j["asset"], G.check_source(a.ready, j["asset"]))
    mo = G.M.library(a.lib)
    stage = stage_dir(a.out, j)
    ref = a.out / "ref" / j["asset"]
    d = directory(a.out, j, a.pilot)
    cfg = config(a.pilot)
    if a.action == "ref":
        reference(src, ref, dev)
    if a.action == "stage":
        prepare(src, mo, stage, j["cap"])
    if a.action in ("low", "high"):
        rebake(src, mo, stage, a.action, a.out / "tools")
    if a.action == "fit":
        if j["arm"] == "BC":
            # Only the shading frame changes. Copy B's exact material payload.
            from train19 import C

            parent = d.parent / (j["key"][:-2] + "B")
            b = load(parent / "fit.json")
            need(b["identity"] == token and b["sha"] == sha(parent / "model.n19"), "bad B reference")
            meta, raw = C.unpack(parent / "model.n19")
            meta["arm"] = "BC"
            f = d / "model.n19"
            sizes = C.pack(f, meta, {k: C.freeze(v) for k, v in raw.items()})
            need(sizes["material"] == b["material_B"], "B material changed")
            for filename in ("curve0.csv", "uv0.csv"):
                shutil.copyfile(parent / filename, d / filename)
            put(
                d / "fit.json",
                dict(
                    b,
                    job=j,
                    sha=sha(f),
                    package_B=f.stat().st_size,
                    header_meta_B=sizes["meta"] + sizes["header"],
                    copied_from=b["sha"],
                    seconds_this_session=0.0,
                    torch_peak_B=0,
                ),
            )
        else:
            train(j, cfg, src, stage, mo, d, dev, token)
    if a.action == "audit":
        audit(j, src, mo, d, stage, ref, cfg, dev, a.pilot)


def receipt(d, files, identity, name):
    return dict(identity=identity, files={p: sha(d / p) for p in sorted(files)}, label=name)


def sealed(d, identity, name, files=None):
    p = d / (name + ".receipt.json")
    if not p.exists():
        return False
    obj = load(p)
    if files is None:
        files = list(obj["files"])
    need(
        files and obj == receipt(d, files, identity, name),
        "changed or incomplete receipt " + str(d) + " " + name,
    )
    return True


def curves(j):
    return ["curve0.csv"] + (["curve1.csv"] if j["arm"] == "S" else [])


def training_files(j):
    return ["model.n19", "fit.json"] + curves(j) + [f.replace("curve", "uv") for f in curves(j)]


def audit_files(j):
    return ["audit.json", "views.csv", "surface.csv", "parity.csv", "timing.csv"] + (
        [] if j["arm"] == "H" else ["temporal.csv", "switch.csv", "motion.csv"]
    )


def expected(j):
    return training_files(j) + audit_files(j)


def validate_fit(d, j, token, pilot):
    fit = load(d / "fit.json")
    cfg = config(pilot)
    need(fit["device"] == "cuda" and fit["identity"] == token and fit["job"] == j, "fit mismatch")
    need(
        fit["package_B"]
        == (d / "model.n19").stat().st_size
        == sum(fit[k] for k in ["material_B", "mesh_B", "header_meta_B", "aux_B"]),
        "cost accounting",
    )
    need(fit["sha"] == sha(d / "model.n19"), "bitstream digest")
    for file in curves(j):
        samples = rows(d / file.replace("curve", "uv"))
        need(
            len(samples) == 33 and all(float(x["color_gap"]) < 1e-5 for x in samples),
            "UV diagnostics or drift",
        )
        items = rows(d / file)
        need(
            int(items[-1]["step"]) == cfg["warm"] + cfg["steps"] + cfg["refit"]
            and items[-1]["phase"] == "refit",
            "missing refit",
        )
        if j["arm"] in ("D", "E", "F"):
            traces = [v for v in items if int(v["probe"])]
            need(len(traces) >= 2 and fit["predictor_B"] > 0, "no probe or MLP")
            for k in ["appearance_cage", "appearance_predictor", "appearance_head"]:
                need(
                    (max(float(v[k]) for v in traces) > 0) == (j["arm"] != "D" or k == "appearance_head"),
                    "gradients " + k,
                )
    return fit


def validate(d, j, token, pilot):
    from judge18 import views

    fit = validate_fit(d, j, token, pilot)
    note = load(d / "audit.json")
    need(note["identity"] == token and note["matched"] == fit["sha"], "different stream")
    single = j["arm"] == "H"
    levels = (
        ["high"] if single else ["low", "mid", "high"] + (["no_mlp"] if j["arm"] in ("D", "E", "F") else [])
    )
    cams = ["front_full"] if pilot else views.keys(j["asset"])
    v = rows(d / "views.csv")
    grid = {(x["view"], x["level"], x["channel"]) for x in v}
    need(
        len(v) == len(grid) and grid == {(k, g, c) for k in cams for g in levels for c in ("pbr", "color")},
        "missing view",
    )
    need(len(rows(d / "parity.csv")) == 3 * fit["groups"], "shader coverage")
    need(len(rows(d / "timing.csv")) == (1 if single else 2), "timing coverage")
    need(
        len(rows(d / "surface.csv"))
        == (1 if pilot else len(P["test_poses"])) * (len(levels) - int(not single)),
        "surface coverage",
    )
    if not single:
        need(len(rows(d / "motion.csv")) == (9 if pilot else 123), "pose coverage")
        need(len(rows(d / "switch.csv")) == len(cams), "switch coverage")
        need(len(rows(d / "temporal.csv")) == (6 if pilot else 24), "sequence coverage")
    return note


def deps(j):
    tasks = ["ref"]
    if j["arm"] != "H":
        tasks += ["stage"]
    if j["arm"] in ("B", "BC", "S"):
        tasks += ["low"]
    if j["arm"] == "S":
        tasks += ["high"]
    return tasks


def prep_dir(out, j, kind):
    if kind == "ref":
        return out / "ref" / j["asset"]
    return stage_dir(out, j) if kind == "stage" else stage_dir(out, j) / kind


def check_prepared(out, j, token):
    for k in deps(j):
        d = prep_dir(out, j, k)
        need(sealed(d, token, k), "missing " + k)


def prepare_all(a, token, progress):
    failed = set()
    seen = set()
    # One preparation per asset / requested cap. H is independent of the cage.
    for j in plan():
        for k in deps(j):
            d = prep_dir(a.out, j, k)
            if d in seen:
                continue
            seen.add(d)
            if k in ("low", "high") and stage_dir(a.out, j) in failed:
                failed.add(d)
                continue
            if sealed(d, token, k):
                continue
            d.mkdir(parents=True, exist_ok=True)
            if not invoke(a, j, k, d, False, progress):
                failed.add(d)
                continue
            files = [
                x.name
                for x in d.iterdir()
                if x.is_file()
                and x.suffix in (".json", ".csv", ".npy", ".n18")
                and not x.name.endswith("receipt.json")
            ]
            need(files, "no prepared data")
            put(d / (k + ".receipt.json"), receipt(d, files, token, k))
    return failed


def invoke(a, j, k, d, pilot, progress):
    log = d / (k + ".log")
    msg = ("pilot " if pilot else "") + j["key"] + " " + k
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)
    progress["active"] = msg
    progress["updated"] = time.time()
    put(a.out / "progress.json", progress)
    args = [
        sys.executable,
        "-u",
        str(HERE / "run19.py"),
        k,
        "--out",
        str(a.out),
        "--job",
        j["key"],
        "--ready",
        str(a.ready),
        "--lib",
        str(a.lib),
    ]
    if pilot:
        args += ["--pilot"]
    with log.open("ab") as f:
        code = subprocess.call(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if code:
        print("FAILED", msg, code, log, flush=True)
    return code == 0


def process(a, j, token, pilot, blocked, progress):
    d = directory(a.out, j, pilot)
    if any(prep_dir(a.out, j, k) in blocked for k in deps(j)):
        return "BLOCKED"
    if j["arm"] == "BC" and not (d.parent / (j["key"][:-2] + "B") / "fit.receipt.json").is_file():
        return "BLOCKED"
    d.mkdir(parents=True, exist_ok=True)
    if sealed(d, token, "done", expected(j)):
        return "DONE"
    if not sealed(d, token, "fit", training_files(j)):
        if not invoke(a, j, "fit", d, pilot, progress):
            return "FAILED"
        validate_fit(d, j, token, pilot)
        put(d / "fit.receipt.json", receipt(d, training_files(j), token, "fit"))
    # Free only transient Adam checkpoints after the immutable stream is verified.
    for i in range(len(curves(j))):
        (d / f"checkpoint-{i}.pt").unlink(missing_ok=True)
    if not invoke(a, j, "audit", d, pilot, progress):
        return "FAILED"
    validate(d, j, token, pilot)
    put(d / "done.receipt.json", receipt(d, expected(j), token, "done"))
    return "DONE"


def gate_check(root, token):
    gate = load(root / "gate.json")
    need(gate["status"] == "GPU_PASS" and gate["identity"] == token, "no GPU_PASS")
    for j in pilot_plan():
        d = directory(root, j, True)
        need(sealed(d, token, "done", expected(j)), "pilot incomplete")
        validate(d, j, token, True)


def verify(root, token):
    gate_check(root, token)
    prog = load(root / "progress.json")
    need(prog["identity"] == token and prog["status"] in ("COMPLETE", "PARTIAL"), "queue not finished")
    states = prog["jobs"]
    need(
        set(states) == {j["key"] for j in plan()}
        and set(states.values()) <= set(["DONE", "FAILED", "BLOCKED"]),
        "job states",
    )
    checks = {}
    for j in plan():
        d = directory(root, j, False)
        if states[j["key"]] != "DONE":
            need(not (d / "done.receipt.json").exists(), "finished row omitted")
            continue
        need(sealed(d, token, "done", expected(j)), "missing job receipt")
        validate(d, j, token, False)
        checks[j["key"]] = sha(d / "done.receipt.json")
    seen = set()
    for j in plan():
        if j["key"] not in checks:
            continue
        for k in deps(j):
            target = prep_dir(root, j, k)
            if target not in seen:
                need(sealed(target, token, k), "missing prepared file")
                seen.add(target)
    fail = list(states.values()).count("FAILED")
    block = list(states.values()).count("BLOCKED")
    need(
        prog["completed"] == len(checks) and (prog["status"] == "COMPLETE") == (not fail and not block),
        "totals",
    )
    return dict(
        status=prog["status"],
        identity=token,
        planned=len(states),
        verified=len(checks),
        failed=fail,
        blocked=block,
        receipts=digest(checks),
    )


def monitor(root, stop):
    columns = "utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm"
    path = root / "gpu.csv"
    if not path.exists():
        path.write_text("utc_s," + columns + "\n", encoding="utf8")
    while not stop.is_set():
        try:
            line = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=" + columns, "--format=csv,noheader,nounits", "-i", "0"],
                text=True,
                timeout=12,
            ).strip()
            items = [float(x) for x in line.split(",")]
            if len(items) == 6:
                with path.open("a", encoding="utf8") as f:
                    f.write(str(time.time()) + "," + ",".join(map(str, items)) + "\n")
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        stop.wait(5)


def execute(a):
    token = identify(a)["identity"]
    if a.action == "verify":
        result = verify(a.out, token)
        put(a.out / "verified.json", result)
        print(result, flush=True)
        return 0 if result["status"] == "COMPLETE" else 2
    with lock(a.out, "child"):
        pass
    start = time.time()
    prev = a.out / "progress.json"
    if a.action == "check" and prev.exists() and load(prev).get("jobs"):
        gate_check(a.out, token)
        print("GPU_PASS, existing run preserved")
        return 0
    progress = dict(
        identity=token, status="CHECKING", active=None, updated=start, completed=0, jobs={}, pilot={}
    )
    put(prev, progress)
    put(a.out / "gate.json", dict(status="CHECKING", identity=token))
    stop = threading.Event()
    watcher = threading.Thread(target=monitor, args=(a.out, stop), daemon=True)
    watcher.start()
    try:
        subprocess.run(
            [sys.executable, str(HERE / "contracts19.py"), "--device", "cuda", "--lib", str(a.lib)],
            cwd=ROOT,
            check=True,
        )
        failed = prepare_all(a, token, progress)
        for j in pilot_plan():
            state = process(a, j, token, True, failed, progress)
            progress["pilot"][j["key"]] = state
            put(prev, progress)
        if any(v != "DONE" for v in progress["pilot"].values()):
            put(a.out / "gate.json", dict(status="PILOT_FAILED", identity=token))
            raise RuntimeError("pilot failure, see progress.json and task logs")
        put(a.out / "gate.json", dict(status="GPU_PASS", identity=token, pilot=len(pilot_plan())))
        gate_check(a.out, token)
        if a.action == "check":
            progress.update(status="CHECKED", active=None)
            put(prev, progress)
            return 0
        progress["status"] = "RUNNING"
        for j in plan():
            state = process(a, j, token, False, failed, progress)
            progress["jobs"][j["key"]] = state
            progress["completed"] = list(progress["jobs"].values()).count("DONE")
            put(prev, progress)
        progress.update(
            status="COMPLETE" if progress["completed"] == len(plan()) else "PARTIAL",
            active=None,
            updated=time.time(),
        )
        put(prev, progress)
        print(progress["status"], progress["completed"], flush=True)
        return 0 if progress["status"] == "COMPLETE" else 2
    finally:
        stop.set()
        watcher.join(timeout=15)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["plan", "check", "all", "verify", "ref", "stage", "low", "high", "fit", "audit"]
    )
    p.add_argument("--job")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--lib", type=Path)
    p.add_argument("--ready", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "19")
    p.add_argument("--background", action="store_true")
    a = p.parse_args()
    if a.action == "plan":
        print(json.dumps(dict(check_plan(), jobs_detail=plan()), indent=2))
        return 0
    need(a.lib is not None and a.ready is not None, "use --lib and --ready")
    for k in ("lib", "ready", "out"):
        setattr(a, k, getattr(a, k).resolve())
    need(a.out.is_relative_to(ROOT / "runs"), "output outside runs/")
    need(not sys.flags.optimize, "do not use -O")
    a.out.mkdir(exist_ok=True, parents=True)
    if a.background:
        need(a.action == "all" and os.name == "nt", "background is for Windows all")
        args = [
            sys.executable,
            "-u",
            str(HERE / "run19.py"),
            "all",
            "--ready",
            str(a.ready),
            "--lib",
            str(a.lib),
            "--out",
            str(a.out),
        ]
        with (a.out / "queue.log").open("ab") as f:
            child = subprocess.Popen(
                args,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        print("PID", child.pid, "log", a.out / "queue.log")
        return 0
    if a.action in ("check", "all", "verify"):
        with lock(a.out):
            return execute(a)
    with lock(a.out, "child"):
        worker(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
