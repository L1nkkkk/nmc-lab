"""NSC17 driver. Execute from a clean checkout. See AGENT.md for Windows."""

import os

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
    os.environ.setdefault(env, "2")
from asset17 import C, E, GS, HERE, Path, S, check_source, image_samples, read, require, save, torch
from learn17 import contract, pilot, pixel_probe
from pipeline17 import Run, key, validated
import shutil, subprocess, sys, time
from contextlib import contextmanager
import traceback, platform, argparse, importlib.metadata as metadata
import csv, hashlib


@contextmanager
def exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "a+b") as f:
        if os.name == "nt":
            import msvcrt

            if not f.tell():
                f.write(b"1")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def environment(a):
    require(not sys.flags.optimize, "Do not disable assertions")
    cfg = read(HERE / "profile.json")
    hw = {}
    if a.device == "cuda":
        require(torch.cuda.is_available(), "CUDA not available. Use the existing NSC14 CUDA Python.")
        name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        require(
            "5060 ti" in name.lower() and props.total_memory > 14 * (1 << 30), "expected RTX 5060 Ti 16 GB"
        )
        require(not torch.is_inference_mode_enabled() and torch.is_grad_enabled(), "training disabled")
        x = torch.randn((128, 128), device="cuda", requires_grad=True)
        (x @ x.T).square().mean().backward()
        require(torch.isfinite(x.grad).all(), "CUDA backward smoke failed")
        hw = dict(
            name=name,
            memory=props.total_memory,
            capability=list(torch.cuda.get_device_capability(0)),
            cuda=torch.version.cuda,
            architectures=torch.cuda.get_arch_list(),
        )
        if a.eager:
            cfg["graphs"] = False
    else:
        cfg.update(
            asset="Beast",
            steps=4,
            points=65536,
            student=32,
            explicit=64,
            seeds=[17],
            graphs=False,
            save_every=2,
            warm=1,
            probe=2,
            smoke_steps=3,
            batches=[2048],
            kd1_max_extra=1,
        )
    src = check_source(a.ready, cfg["asset"])
    files = {}
    for i in range(12, 18):
        folder = HERE.parent / ("nsc" + str(i))
        for p in sorted(folder.glob("*")):
            if p.is_file() and p.suffix in (".py", ".cpp", ".glsl"):
                files[p.relative_to(HERE.parent).as_posix()] = S.sha(p)
    versions = {}
    for pkg in (
        "numpy",
        "torch",
        "libigl",
        "moderngl",
        "ispc_texcomp",
        "texture2ddecoder",
        "zstandard",
        "pillow",
        "scipy",
    ):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "vendored"
    env = dict(
        cfg=cfg,
        device=a.device,
        hardware=hw,
        lib=S.sha(a.lib),
        source=S.sha(src),
        python=sys.version,
        platform=platform.platform(),
        versions=versions,
        files=files,
    )
    token = hashlib.sha256(C.js(env)).hexdigest()
    header = a.out / "environment.json"
    if header.exists():
        require(read(header) == env, "inputs, code or software changed. Select a different --out.")
    else:
        require(not any(p.name != ".lock" for p in a.out.iterdir()), "unrelated files in output")
        if a.device == "cuda":
            require(
                shutil.disk_usage(a.out).free > 26 * (1 << 30), "need space for checkpoints and 4K audits"
            )
        save(header, env)
    print("NSC17", cfg["asset"], a.device, hw.get("name", "preview only"), token[:12], flush=True)
    return cfg, token, src


def preflight(x, choice):
    root = x.root
    evidence = root / "gate.json"
    expected = "GPU_PASS" if x.device == "cuda" else "CPU_TEST_ONLY"
    if evidence.exists():
        gate = read(evidence)
        if gate.get("status") == expected:
            require(gate["token"] == x.token and gate["choice"] == choice, "stale gate")
            for k in ("E1_17", "KD3_17"):
                validated(root / "smoke" / k / "record.json", root)
            x.pilot = gate["pilot"]
            print("verified existing", expected, flush=True)
            return
    save(evidence, dict(status="CHECKING", token=x.token))
    checks = contract(x.b, x.cfg)
    probe = pixel_probe(x.b, x.flat, x.buf["xy"], x.buf["ngrad"])
    pilotfile = root / "pilot.json"
    if pilotfile.exists():
        x.pilot = read(pilotfile)
    else:
        x.pilot = pilot(x.b, x.cfg)
        save(pilotfile, x.pilot)
    # These are separate folders, separate records and never reused as formal jobs.
    for kind in ["E1", "KD3"]:
        tag = kind + "_17"
        if kind == "KD3":
            x.teacher("E1_17")
        x.job(tag, kind, 17, root / "smoke" / tag, steps=x.cfg["smoke_steps"])
    if x.device == "cuda":
        smoke = x.judge.score(*x.pair("KD3_17"), x.flat, root / "smoke/legacy", "legacy")
        require(
            smoke["grid_gpu_B"] > 0 and smoke["changed_pixels"] > 0 and smoke["warm"]["p50_ms"] > 0,
            "no effect or timing for deployed residual",
        )
    for tag in ("E1_17", "KD3_17"):
        x.records.pop(tag)
    x.b.teacher = None
    # Validate GT crop coverage for all frozen audit cameras before long fits.
    for split in ("legacy", "blind"):
        x.judge.reference(split)
    save(
        evidence,
        dict(status=expected, token=x.token, choice=choice, contract=checks, probe=probe, pilot=x.pilot),
    )
    print(expected, flush=True)


def train(x):
    root = x.root
    tags = ["R01", "R02", "R14", "R15", "R16"]

    def run(kind, seed, name=None, steps=None):
        tag = name or kind + "_" + str(seed)
        save(root / "progress.json", dict(active=tag, completed=tags, status="FIT"))
        item = x.job(tag, kind, seed, steps=steps)
        tags.append(tag)
        return item

    for seed in x.cfg["seeds"]:
        suffix = "_" + str(seed)
        for kind in ["E0", "E1", "V0", "V1"]:
            run(kind, seed)
        for kind in ["E0", "E1"]:
            t = kind + suffix
            x.rebake(t)
            tags.append(t + "_rebake")
        if seed == 17:
            pixel = root / "E0-rays.json"
            if not pixel.exists():
                xy, grad, _ = image_samples(x.pair("E0_17")[1], x.buf)
                save(pixel, pixel_probe(x.b, x.load("E0_17"), xy, grad))
            run("E1uv", seed)
        teacher_time = x.teacher("E1" + suffix)
        run("KD2", seed)
        kd = run("KD3", seed)
        x.b.teacher = None
        # Same decoder, independently initialized restarts. Stop near teacher+student GPU fit time.
        first = "V1" + suffix
        group = [first]
        teacher = x.records["E1" + suffix]["fit"]
        target = teacher["train_s"] + kd["fit"]["train_s"]
        elapsed = x.records[first]["fit"]["train_s"]
        base = elapsed
        budget_path = root / ("kd1" + suffix + ".json")
        if budget_path.exists():
            teacher_time = read(budget_path)["teacher_lookup_s"]
        for j in range(x.cfg["kd1_max_extra"]):
            left = target - elapsed
            if j and left < 0.06 * target:
                break
            n = min(x.cfg["steps"], max(2, round(x.cfg["steps"] * left / max(base, 1.0e-6))))
            name = "KD1" + suffix + "_restart" + str(j + 1)
            rec = run("V1", seed + 1009 * (j + 1), name, n)
            elapsed += rec["fit"]["train_s"]
            group.append(name)
        winner = min(group, key=lambda k: key(x.records[k]["val"]))
        save(
            budget_path,
            dict(
                group=group,
                selected_by_val=winner,
                target_fit_s=target,
                actual_fit_s=elapsed,
                matched_within_10pct=abs(elapsed - target) <= 0.10 * target,
                teacher_lookup_s=teacher_time,
                teacher_export_s=teacher["export_s"],
                kd2_total_fit_s=teacher["train_s"] + x.records["KD2" + suffix]["fit"]["train_s"],
            ),
        )
    freeze = dict(
        token=x.token,
        recipe=x.cfg,
        models={tag: x.records[tag]["val"]["surface_sha"] for tag in tags},
        banks={tag: x.records[tag]["val"]["texture_sha"] for tag in tags},
        controls={
            str(s): read(root / ("kd1_" + str(s) + ".json"))["selected_by_val"] for s in x.cfg["seeds"]
        },
    )
    if (root / "freeze.json").exists():
        require(freeze == read(root / "freeze.json"), "changed post-freeze settings")
    else:
        save(root / "freeze.json", freeze)
    save(root / "progress.json", dict(status="EVAL", completed=tags))
    results = x.finish(tags)
    report(root, results, freeze)
    save(
        root / "progress.json",
        dict(status="COMPLETED" if x.device == "cuda" else "CPU_TEST_ONLY", completed=tags),
    )


def report(root, results, freeze):
    rows = {r["tag"]: r for r in results}
    lines = [
        "# NSC 17 · " + freeze["recipe"]["asset"],
        "",
        "CUDA formal"
        if results[0]["device"] == "cuda"
        else "CPU preview only. No quality or speed verdict.",
        "",
        "E1 is the decoded explicit teacher. KD0 uses V1. KD1 uses validation-selected restarts. "
        "KD2 matches sampled GGX. KD3 adds effective normals and vertex supervision. All students retain reference supervision.",
        "",
        "| case | faces | package B | worst blind ROI dB | blind P99 ppm | strict + draw25 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for t, r in rows.items():
        lines.append(
            f"| {t} | {r['draw']} | {r['package_B']} | {r['blind_roi']:.3f} | {r['blind_p99']:.1f} | {r['strict_draw25']} |"
        )
    diffs = []
    for seed, ctrl in freeze["controls"].items():
        for left, right in [
            ("E1_" + seed, "E0_" + seed),
            ("V1_" + seed, "V0_" + seed),
            ("KD3_" + seed, "KD2_" + seed),
            ("KD3_" + seed, "V1_" + seed),
            ("KD3_" + seed, ctrl),
        ]:
            a, b = rows[left], rows[right]
            budget = read(root / ("kd1_" + seed + ".json"))
            diffs.append(
                dict(
                    seed=seed,
                    candidate=left,
                    control=right,
                    delta_worst_blind_roi_db=a["blind_roi"] - b["blind_roi"],
                    delta_p99_ppm=a["blind_p99"] - b["blind_p99"],
                    delta_B=a["package_B"] - b["package_B"],
                    both_pass=a["strict_draw25"] and b["strict_draw25"],
                    restart_time_match=budget["matched_within_10pct"] if right == ctrl else None,
                )
            )
        lines.extend(["", f"Seed {seed} selected {ctrl} by validation. See kd1_{seed}.json for timing."])
    E.writer(root / "pairs.csv", diffs)
    lines.extend(
        [
            "",
            "These are local experiments. Check every paired view before attributing a gain. "
            "Timing excludes loading from warm draws. Texture banks retain source channels apart from BC5 normals. "
            "No full PBR neural codec, ASTC or mobile timing claim.",
        ]
    )
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def monitor(root):
    import threading

    stop = threading.Event()

    def sample():
        cmd = shutil.which("nvidia-smi")
        if not cmd:
            return
        fields = "index,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm"
        target = root / "gpu.csv"
        with target.open("a", encoding="utf8", newline="") as f:
            rows = csv.writer(f)
            if f.tell() == 0:
                rows.writerow(["utc", "phase"] + fields.split(","))
            while not stop.is_set():
                try:
                    q = subprocess.run(
                        [cmd, "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=5,
                        check=True,
                    )
                    progress = read(root / "progress.json") if (root / "progress.json").exists() else {}
                    for row in csv.reader(q.stdout.splitlines()):
                        rows.writerow(
                            [
                                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                progress.get("active", progress.get("status", "CHECK")),
                            ]
                            + [x.strip() for x in row]
                        )
                    f.flush()
                except (OSError, subprocess.SubprocessError, ValueError):
                    pass
                stop.wait(3.0)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    return stop


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("check", "train", "all", "test"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--eager", action="store_true")
    for k in ["out", "ready", "lib"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    require(
        (a.command == "test") == (a.device == "cpu"),
        "CPU permitted only with test. CUDA required for formal training.",
    )
    for k in ("out", "lib", "ready"):
        setattr(a, k, getattr(a, k).resolve())
    with exclusive(a.out):
        cfg, token, src = environment(a)
        if a.command == "train":
            gate = read(a.out / "gate.json")
            require(
                gate.get("status") == "GPU_PASS" and gate["token"] == token, "CUDA check must pass first"
            )
        x = Run(a.out, GS.load_glb_scene(cfg["asset"], src), a.lib, a.device, cfg, token)
        monitor_stop = monitor(a.out) if a.device == "cuda" else None
        start = time.perf_counter()
        try:
            choice = x.prepare()
            preflight(x, choice)
            if a.command != "check":
                train(x)
            print("Finished this invocation", round(time.perf_counter() - start, 1), "s", a.out, flush=True)
        except Exception:
            save(
                a.out / "last_failure.json",
                dict(trace=traceback.format_exc(), command=a.command, token=token),
            )
            raise
        finally:
            if monitor_stop:
                monitor_stop.set()
            x.close()


if __name__ == "__main__":
    main()
