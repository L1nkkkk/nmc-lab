"""One executor for the 5060 Ti run. Negative quality results are completed measurements."""

from jobs18 import *
import argparse, gc
import bank18 as B, geo18 as G, judge18 as J, repair18


def configure(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["all", "check", "verify", "smoke", "verify-smoke", "plan"])
    for k in ["lib", "ready", "out", "ntc", "reuse"]:
        p.add_argument("--" + k, type=Path)
    a = p.parse_args(argv)
    z = a.profile = read(HERE / "profile.json")
    a.smoke = a.action in ("smoke", "verify-smoke")
    a.assets = z["assets"]
    a.cages = z["cages"]
    a.methods = z["methods"]
    a.caps = z["caps"]
    a.device = "cuda"
    a.steps = z["uv_steps"]
    a.reps = z["reps"]
    a.size = z["render"]
    a.eval_times = z["pose_times"]
    a.samples = z["samples"]
    if a.smoke:
        a.device = "cpu"
        a.steps = 4
        a.reps = 0
        a.size = [960, 540]
        a.eval_times = [0.137]
        a.samples = 2048
        a.assets = ["Beast"]
        a.cages = a.assets
        a.methods = ["flat0", "loop_safe", "loop_safe_uv"]
        a.caps = [0.125]
    if a.action != "plan":
        for k in ["lib", "ready", "out"]:
            if not getattr(a, k):
                p.error("missing --" + k)
            setattr(a, k, getattr(a, k).resolve())
        if a.ntc:
            a.ntc = a.ntc.resolve()
        require(a.lib.is_file() and a.ready.is_dir(), "invalid input paths")
    return a


class Queue:
    def __init__(self, a, key):
        self.a = a
        self.key = key
        self.mo = M.library(a.lib)
        self.src = None
        self.judge = None

    def close(self):
        if self.judge:
            self.judge.close()
        self.judge = None
        self.src = None
        gc.collect()

    def work(self, j, path, parents):
        a = self.a
        op = j["op"]
        if op == "ntc":
            B.test_cli(a.ntc, path)
            return dict(binary=sha(a.ntc))
        name = j["asset"]
        home = a.out / name
        if self.src is None or self.src.name != name:
            self.close()
            self.src = GS.load_glb_scene(name, check_source(a.ready, name))
        src = self.src
        mo = self.mo
        if op in ("reference", "render") and self.judge is None:
            self.judge = J.Judge(a, src)
        if op == "reference":
            return self.judge.reference(path)
        if op == "geometry":
            B.base_files(src, mo, path)
            return dict(source_F=count(src))
        if op == "rebake":
            B.make_rebake(src, mo, path, home / "geometry", a.out / "tools")
            return dict(normal_images=len(list(path.glob("*.npy"))))
        if op == "bank":
            if self.judge:
                self.judge.release()

            def part(where, fn):
                return unit(a.out, where, self.key, parents, fn)["value"]

            return B.build_bank(
                src,
                path,
                j["bpp"],
                a.profile["ntc_steps"],
                job_root(a, name + "/normal") / name / "normal" if j["rb"] else None,
                a.ntc,
                part,
            )
        if op == "cage":
            prev = a.out / j["deps"][0] if j["deps"] else None
            return G.build(a, src, mo, path, j["cap"], j["tag"], prev)

        def value(key):
            return read(job_root(a, key) / key / "done.json")["value"]

        if op == "selection":
            score = [(value(x)["train_score"], x) for x in j["deps"]]
            return dict(
                method="min_train_score", selected=min(score)[1], first=score[0][0], second=score[1][0]
            )
        if op == "residual":
            from rate18 import probe

            selected = j["deps"][0] if a.smoke else value(j["deps"][0])["selected"]
            key = selected.split("/eval-")[1]
            tag = key.split("-", 1)[1]
            return probe(a, src, mo, path, home / key / "shape.n18", tag, j["cap"])
        mesh = j["mesh"]
        mesh_home = job_root(a, name + "/eval-" + mesh) / name
        f = (
            mesh_home / "geometry" / (mesh + ".n17")
            if mesh in ("full", "half")
            else mesh_home / mesh / "shape.n18"
        )
        if op == "surface":
            return G.evaluate_mesh(src, mo, f, path, a, j.get("cap"), j.get("tag"))
        if op != "render":
            raise RuntimeError("unknown job")
        base = value(j["deps"][1])
        bank = value(j["deps"][2])
        rec = G.decode_geo(f, mo)
        require(sha(f) == base["mesh_sha"] and count(rec) == base["draw_F"], "geometry identity")
        ref = job_root(a, name + "/B0") / name / "B0"
        material = job_root(a, name + "/" + j["bank"]) / name / j["bank"]
        y = self.judge.evaluate(path, rec, material, ref, path.name)
        g = a.profile["gates"]
        return dict(
            asset=name,
            mesh=mesh,
            bank=j["bank"],
            source_F=count(src),
            **base,
            **y,
            texture_B=bank["texture_B"],
            package_B=base["mesh_B"] + bank["texture_B"],
            passes_numeric_screen=bool(
                y["valid"]
                and base["p99"] <= g["p99_ppm"]
                and base["angle"] < g["angle_deg"]
                and y["pbr_worst_db"] >= g["roi_db"]
                and y["min_iou"] >= g["iou"]
                and y["min_edge"] >= g["edge"]
            ),
            motion_zero_vs_flat=all(
                base["refine_first_" + k] == 0 for k in ["vs_flat", "separated", "degenerate"]
            )
            if "refine_first_vs_flat" in base
            else None,
        )


def run(a):
    plan = make_plan(a)
    if a.action == "plan":
        from collections import Counter

        print(len(plan), Counter(j["op"] for j in plan))
        return 0
    require(sys.flags.optimize == 0, "Python -O disabled checks")
    root = a.out
    if a.reuse is not None:
        prev = a.reuse.resolve(strict=True)
        require(
            prev != root and prev not in root.parents and root not in prev.parents,
            "original and output directories must be separate",
        )
    with exclusive(root):
        env = environment(a)
        repair18.attach(a, plan, env)
        key = digest(dict(env=env, plan=plan))
        if (root / "identity.json").exists():
            require(
                read(root / "identity.json")["key"] == key,
                "code, inputs, tools or environment changed. Use a fresh run directory.",
            )
        else:
            require(not a.action.startswith("verify"), "unknown run")
            require(
                not any(x.name != "writer.lock" for x in root.iterdir()), "destination contains another run"
            )
            save(root / "identity.json", dict(key=key, env=env, plan=plan))
        if a.action.startswith("verify"):
            done = verify(a, plan, env, key, partial=True)
            print("Verified", done, "/", len(plan))
            return 0 if done == len(plan) else 2
        save(root / "gate.json", dict(status="CHECKING", identity=key))
        r = J.open_renderer(a)
        gl = r.ctx.info["GL_RENDERER"]
        r.ctx.release()
        M.library(a.lib)
        gate = "CPU_SMOKE" if a.smoke else "GPU_PASS"
        save(root / "gate.json", dict(status=gate, identity=key, gl=gl))
        if a.action == "check":
            print(gate)
            if a.prior:
                probe = root / "ntc-check"

                def check_ntc():
                    B.test_cli(a.ntc, probe)
                    return dict(binary=sha(a.ntc))

                unit(root, probe, key, [], check_ntc)
                print("NTC_PASS", probe / "ntc_check.csv", flush=True)
            return 0
        queue = Queue(a, key)
        jobs = {}
        hashes = {}
        active = ["setup"]
        stop = threading.Event()
        monitor = threading.Thread(target=telemetry, args=(a, stop, active), daemon=True)
        if not a.smoke:
            monitor.start()

        def progress(status):
            save(
                root / "progress.json",
                dict(
                    status=status,
                    jobs=jobs,
                    planned=len(plan),
                    completed=sum(v == "DONE" for v in jobs.values()),
                    active=active[0],
                    updated=utc(),
                ),
            )

        try:
            for i, j in enumerate(plan):
                k = active[0] = j["id"]
                path = root / k
                if inherited(a, k):
                    jobs[k] = "DONE"
                    hashes[k] = a.prior.hashes[k]
                    continue
                if any(jobs[d] != "DONE" for d in j["deps"]):
                    jobs[k] = "BLOCKED"
                    progress("RUNNING")
                    continue
                parents = [hashes[d] for d in j["deps"]]
                print(f"{i + 1}/{len(plan)} {k}", flush=True)
                progress("RUNNING")
                try:
                    unit(root, path, key, parents, lambda: queue.work(j, path, parents))
                    jobs[k] = "DONE"
                    hashes[k] = sha(path / "done.json")
                except Exception as e:
                    jobs[k] = "FAILED"
                    fault = traceback.extract_tb(e.__traceback__)[-1]
                    save(
                        path / "error.json",
                        dict(
                            type=type(e).__name__,
                            file=Path(fault.filename).name,
                            line=fault.lineno,
                            trace=traceback.format_exc(),
                            utc=utc(),
                        ),
                    )
                    traceback.print_exc()
                    queue.close()
                progress("RUNNING")
        finally:
            stop.set()
            if monitor.is_alive():
                monitor.join(12)
            queue.close()
        active[0] = ""
        ok = all(x == "DONE" for x in jobs.values())
        progress("MEASURED" if ok else "PARTIAL")
        done = verify(a, plan, env, key, partial=not ok)
        print("Verified", done, "/", len(plan))
        return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(run(configure()))
