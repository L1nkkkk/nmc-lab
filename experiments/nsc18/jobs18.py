"""Fixed work list. Content-checked resumable receipts for jobs and NTC material sets."""

from common18 import *
import contextlib, subprocess, threading, traceback, shutil, datetime, platform, importlib.metadata


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def digest(value):
    return hashlib.sha256(C.js(value)).hexdigest()


@contextlib.contextmanager
def exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "writer.lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def environment(a):
    versions = {
        p: importlib.metadata.version(p)
        for p in (
            "torch",
            "numpy",
            "scipy",
            "libigl",
            "moderngl",
            "Pillow",
            "ispc_texcomp",
            "texture2ddecoder",
            "zstandard",
        )
    }
    files = {}
    for name in ("nsc12", "nsc13", "nsc14", "nsc15", "nsc16", "nsc17", "nsc18"):
        for path in sorted((HERE.parent / name).glob("*")):
            if path.suffix in (".py", ".cpp") or path.name == "profile.json":
                files[name + "/" + path.name] = hashlib.sha256(
                    path.read_bytes().replace(b"\r\n", b"\n")
                ).hexdigest()
    try:
        git = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        git = "unversioned"
    if a.device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable")
        gpu = torch.cuda.get_device_properties(0)
        require("5060 ti" in gpu.name.lower() and gpu.total_memory > 15 * 1024**3, "wrong GPU")
        device = gpu.name
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"], text=True
        ).strip()
        q = torch.ones((64, 64), device="cuda", requires_grad=True)
        (q @ q).sum().backward()
        require(float(q.grad[0, 0]) == 128.0, "CUDA backward failed")
        uv = torch.zeros(1, 1, 8, 2, device="cuda", requires_grad=True)
        torch.nn.functional.grid_sample(
            torch.arange(64.0, device="cuda").view(1, 1, 8, 8), uv, align_corners=False
        ).sum().backward()
        require(float(uv.grad.norm()) > 0.0, "CUDA registration probe failed")
        require(
            shutil.disk_usage(a.out).free > 24 * 1024**3,
            "insufficient storage for cached assets and records",
        )
    else:
        device = "CPU_SMOKE"
        driver = ""
    return dict(
        source_commit=git,
        code_sha=digest(files),
        files=files,
        python=platform.python_version(),
        versions=versions,
        device=device,
        driver=driver,
        cuda=torch.version.cuda,
        library=sha(a.lib),
        cli=sha(a.ntc) if a.ntc and a.ntc.is_file() else "MISSING",
        protocol=a.profile,
        smoke=a.smoke,
        inputs={n: sha(check_source(a.ready, n)) for n in a.assets},
    )


def receipt(root, folder, env, parents=(), deep=True):
    p = folder / "done.json"
    r = read(p)
    require(
        r["env"] == env and r["deps"] == list(parents) and r["unit"] == folder.relative_to(root).as_posix(),
        "receipt identity",
    )
    for file, h in r["outputs"].items():
        q = folder / file
        require(
            q.is_file() and q.stat().st_size == h[0] and (not deep or sha(q) == h[1]),
            "receipt hash mismatch " + file,
        )
    return r


def unit(root, folder, env, parents, fn):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "done.json"
    if path.exists():
        try:
            return receipt(root, folder, env, parents)
        except Exception:
            path.replace(folder / ("previous-" + str(time.time_ns()) + ".json"))
    start = time.perf_counter()
    value = fn()
    files = {}
    for f in sorted(folder.rglob("*")):
        if (
            f.is_file()
            and f.name != "done.json"
            and not f.name.startswith("previous-")
            and f.suffix in (".json", ".csv", ".ntc", ".bc5", ".bc7", ".npy", ".png", ".n17", ".n18")
        ):
            files[f.relative_to(folder).as_posix()] = [f.stat().st_size, sha(f)]
    result = dict(
        env=env,
        unit=folder.relative_to(root).as_posix(),
        deps=list(parents),
        value=value,
        elapsed_s=time.perf_counter() - start,
        finished=utc(),
        outputs=files,
    )
    save(path, result)
    return read(path)


def make_plan(a):
    plan = []

    def job(k, fn, *deps, **kw):
        plan.append(dict(id=k, op=fn, deps=list(deps), **kw))

    job("ntc-check", "ntc")
    for name in a.assets:

        def j(s, op, *deps, **kw):
            job(
                name + "/" + s,
                op,
                *[name + "/" + d if d != "ntc-check" else d for d in deps],
                asset=name,
                **kw,
            )

        j("B0", "reference")
        j("geometry", "geometry")
        for tag in ("full", "half"):
            j("eval-" + tag, "surface", "geometry", mesh=tag)
        j("normal", "rebake", "geometry")
        # Put CPU/cage and all non-NTC controls ahead of potentially lengthy CLI sweeps.
        j("bc", "bank", bpp=0, rb=False)
        j("bc-r", "bank", "normal", bpp=0, rb=True)
        candidates = []
        if name in a.cages:
            for c in a.caps:
                prefix = "C" + str(int(1000 * c)) + "-"
                for tag in a.methods:
                    key = prefix + tag
                    deps = [key.removesuffix("_uv")] if tag.endswith("_uv") else []
                    j(key, "cage", *deps, cap=c, tag=tag)
                    j("eval-" + key, "surface", key, mesh=key, cap=c, tag=tag)
                    candidates.append((key, tag))
                if not a.smoke:
                    for op in ("loop", "pn"):
                        ids = ["eval-" + prefix + v + op + "_safe" for v in ("", "alt_")]
                        j("select-" + prefix + op, "selection", *ids)
                        j("rate-" + prefix + op, "residual", "select-" + prefix + op, cap=c)
                else:
                    j("rate-" + prefix + "loop", "residual", "eval-" + prefix + "loop_safe", cap=c)

        def draw(key, mesh, bank):
            j(key, "render", "B0", "eval-" + mesh, bank, mesh=mesh, bank=bank)

        draw("B1", "full", "bc")
        draw("B1D", "half", "bc")
        for key, tag in candidates:
            draw("BC-" + key, key, "bc")
        draw("B1R", "half", "bc-r")
        if a.smoke:
            continue
        for rate in a.profile["rates"]:
            bank = "ntc" + str(rate)
            j(bank, "bank", "ntc-check", bpp=rate, rb=False)
            j(bank + "-r", "bank", "ntc-check", "normal", bpp=rate, rb=True)
            draw("B2-" + bank, "full", bank)
            draw("B3-" + bank, "half", bank)
            if rate == 4:
                for key, tag in candidates:
                    if tag in a.profile["matched_ntc"]:
                        draw("N4-" + key, key, bank)
            draw("B4-" + bank, "half", bank + "-r")
    if a.smoke:
        plan = plan[1:]
    seen = set()
    for jobinfo in plan:
        require(set(jobinfo["deps"]) <= seen and jobinfo["id"] not in seen, "invalid DAG")
        seen.add(jobinfo["id"])
    return plan


def telemetry(a, stop, active):
    keys = "utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu"
    name = a.out / "gpu.csv"
    with name.open("a", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        if not f.tell():
            w.writerow(["utc", "job", "gpu_pct", "mem_ctl_pct", "used_MiB", "watts", "clock_MHz", "temp_C"])
        while not stop.is_set():
            try:
                line = subprocess.check_output(
                    ["nvidia-smi", "-i", "0", "--query-gpu=" + keys, "--format=csv,noheader,nounits"],
                    timeout=8,
                    text=True,
                )
                v = [x.strip() for x in line.strip().split(",")]
                if len(v) == 6:
                    w.writerow([utc(), active[0], *v])
                    f.flush()
            except Exception:
                pass
            stop.wait(3)


def inherited(a, k):
    prior = getattr(a, "prior", None)
    return prior is not None and k in prior.hashes


def job_root(a, k):
    return a.prior.root if inherited(a, k) else a.out


def verify(a, plan, env, key, partial=False):
    rows = []
    parents = {}
    progress = read(a.out / "progress.json")
    require(read(a.out / "gate.json")["status"] == ("CPU_SMOKE" if a.smoke else "GPU_PASS"), "gate status")
    for j in plan:
        k = j["id"]
        origin = job_root(a, k)
        f = origin / k
        if inherited(a, k):
            require(
                progress["jobs"].get(k) == "DONE" and sha(f / "done.json") == a.prior.hashes[k],
                "prior receipt no longer matches " + k,
            )
        if progress["jobs"].get(k) != "DONE":
            require(partial, "incomplete " + k)
            continue
        vals = [parents[d] for d in j["deps"]]
        r = receipt(origin, f, a.prior.key if inherited(a, k) else key, vals)
        if j["op"] == "ntc":
            with (f / "ntc_check.csv").open(encoding="utf8", newline="") as stream:
                observations = list(csv.DictReader(stream))
            require(
                [(z["swizzle"], z["channel"]) for z in observations]
                == [(s, c) for s in ("RGB", "RG", "R", "RGBA") for c in s]
                and all(0 <= float(z["mae"]) < 32 for z in observations),
                "NTC channel sanity mismatch",
            )
        parents[k] = sha(f / "done.json")
        v = r["value"]
        if j["op"] == "render":
            require(v["views"] >= 2 and v["mesh_B"] + v["texture_B"] == v["package_B"], "rate ledger")
            require(len(list(csv.DictReader((f / "views.csv").open()))) == 2 * v["views"], "image rows")
            if not a.smoke:
                require(len(read(f / "draw.json")["raw_ms"]) == a.reps, "GPU query count")
        if j["op"] == "surface":
            require(
                len(list(csv.DictReader((f / "surface.csv").open()))) == len(a.eval_times),
                "geometry samples",
            )
            if "cap" in j:
                require(len(list(csv.DictReader((f / "motion.csv").open()))) == 82, "motion rows")
        if j["op"] == "residual":
            rates = list(csv.DictReader((f / "rate.csv").open()))
            require(len(rates) == v["rows"], "missing residual rate")
            for t in a.profile["residual_ppm"]:
                zs = [x for x in rates if int(x["threshold_rest_ppm"]) == t]
                require(
                    len({x["target_sha"] for x in zs}) == 1 and (len(zs) == 3 or not int(zs[0]["active"])),
                    "unequal targets",
                )
        if j["op"] == "bank":
            layout = read(f / "layout.json")
            require(
                sum((f / p).stat().st_size for s in layout["sets"] for p in s["blobs"])
                + (f / "layout.json").stat().st_size
                == v["texture_B"],
                "material layout",
            )
            require(len(layout["sets"]) == v["groups"], "group count")
        rows.append(dict(job=k, receipt_sha=parents[k]))
    require(rows and (partial or len(rows) == len(plan)), "no verifiable data")
    save(
        a.out / "verified.json",
        dict(
            identity=key,
            verified=len(rows),
            planned=len(plan),
            manifest=digest(rows),
            progress_sha=sha(a.out / "progress.json"),
            status="COMPLETE" if len(rows) == len(plan) else "PARTIAL",
        ),
    )
    return len(rows)
