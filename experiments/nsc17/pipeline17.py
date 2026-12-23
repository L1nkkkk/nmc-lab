"""Frozen source, resumable artifacts and on-disk teacher supervision."""

from asset17 import (
    C,
    E,
    HERE,
    M,
    S,
    TRAIN,
    U,
    controls,
    decode,
    gather,
    image_samples,
    np,
    pose_pack,
    read,
    require,
    save,
    save_model,
    shape,
    torch,
    write_npz,
)
from learn17 import Bank, coordinates, fit, frames_np, interp, sync
import gc, json, sys, time, zipfile
from score17 import Judge, animation
import subprocess, shutil
import ispc_texcomp as ispc
import zstandard as zstd
from uuid import uuid4


def backup(path):
    if path.exists():
        path.rename(path.with_name(path.name + ".interrupted-" + uuid4().hex[:8]))


def seal(receipt, root, paths, **meta):
    save(receipt, dict(meta, files={p.relative_to(root).as_posix(): S.sha(p) for p in paths}))


def validated(path, root, verify=True):
    obj = read(path)
    if verify:
        for k, h in obj["files"].items():
            require(S.sha(root / k) == h, "changed artifact " + k)
    return obj


def compile_match(root):
    # Use short relative source and output paths when possible on Windows.
    return U.compile_matcher(root / "native")


def retexture(path, srcpath, grid, device):
    """Fold the explicit two-channel corrections and really re-encode every normal map."""
    tmp = path.with_suffix(".partial")
    g = torch.as_tensor(grid, device=device)
    with (
        zipfile.ZipFile(srcpath) as reader,
        zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as out,
    ):
        desc = json.loads(reader.read("manifest.json"))
        layout = desc["layout"]
        group = 0
        for im, row in enumerate(layout):
            fmt, w, h, _ = row
            if fmt != "bc5":
                blob = reader.read(str(im))
            else:
                base = S.load_image(reader, layout, im)[:, :, :2].copy()
                for start in range(0, h, 128):
                    end = min(start + 128, h)
                    pix = torch.arange(start * w, end * w, device=device)
                    uv = torch.stack((pix % w, pix // w), 1).float().add_(0.5)
                    uv[:, 0] /= w
                    uv[:, 1] /= h
                    val = interp(g, uv, torch.full_like(pix, group))
                    xy = torch.as_tensor(base[start:end], device=device).float()
                    xy = xy + (0.45 * 127.5) * val.tanh().view(end - start, w, 2)
                    base[start:end] = xy.round().clamp(0, 255).byte().cpu().numpy()
                block = ispc.compress_blocks_bc5(ispc.RGBASurface(base.tobytes(), w, h, w * 2))
                require(len(block) == w * h, "wrong BC5 size")
                blob = zstd.ZstdCompressor(level=9).compress(block)
                row[3] = len(blob)
                group += 1
            out.writestr(zipfile.ZipInfo(str(im)), blob)
        require(group == len(grid), "missing map")
        out.writestr(zipfile.ZipInfo("manifest.json"), C.js(desc))
    tmp.replace(path)
    return dict(
        input=desc["input"],
        texture_sha=S.sha(path),
        texture_B=path.stat().st_size,
        bc5_zstd_B=sum(r[3] for r in layout if r[0] == "bc5"),
    )


def key(row):
    return (row["safety"] > 0, -row["worst_roi"], row["p99"])


class Run:
    def __init__(self, root, src, lib, device, cfg, token):
        self.root = root
        self.src = src
        self.lib = lib
        self.mo = M.library(lib)
        self.device = device
        self.cfg = cfg
        self.token = token
        self.fn = compile_match(root)
        self.judge = Judge(src, self.mo, device, root)
        self.records = {}
        self.b = None
        self.pilot = None

    def close(self):
        self.judge.close()

    def record(self, tag, folder, bank, flat, extra=None, decode_check=False):
        model = folder / "surface.n17"
        receipt = folder / "record.json"
        if receipt.exists():
            self.records[tag] = validated(receipt, self.root)
            return self.records[tag]
        if decode_check:
            if self.device == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(HERE / "score17.py"),
                    "--surface",
                    str(model),
                    "--lib",
                    str(self.lib),
                    "--bank",
                    str(bank),
                    "--out",
                    str(folder),
                    "--device",
                    self.device,
                ],
                check=True,
            )
        if self.device == "cuda":
            # Leave VRAM for native 4K samplers outside the torch allocator.
            gc.collect()
            torch.cuda.empty_cache()
        score = self.judge.score(model, bank, flat, folder / "val", "val")
        require(score["tag"] == tag, "tag mismatch")
        require(tag in ("R01", "R02") or score["draw25"], "exceeds triangle cap")
        paths = [model, bank, folder / "val/score.json"]
        if decode_check:
            paths.append(folder / "standalone.json")
        seal(
            receipt,
            self.root,
            paths,
            tag=tag,
            model=model.relative_to(self.root).as_posix(),
            bank=bank.relative_to(self.root).as_posix(),
            val=score,
            fit=extra or {},
        )
        self.records[tag] = read(receipt)
        print(
            "validation", tag, score["draw"], round(score["worst_roi"], 3), score["package_B"], flush=True
        )
        return self.records[tag]

    def pair(self, tag):
        rec = self.records[tag]
        return self.root / rec["model"], self.root / rec["bank"]

    def load(self, tag):
        return decode(self.pair(tag)[0], self.mo)[0]

    def prepare(self):
        root = self.root
        stage = root / "stage"
        stage.mkdir(exist_ok=True)
        original = stage / "source.textures"
        info = S.texture_bank(self.src, original)

        def folder(tag):
            f = stage / tag
            f.mkdir(exist_ok=True)
            return f

        if not all((folder(k) / "record.json").exists() for k in ("R01", "R02")):
            d, octets, extra = controls(self.src, self.mo)
        for tag in ("R01", "R02"):
            f = folder(tag)
            if not (f / "record.json").exists():
                save_model(
                    f / "surface.n17",
                    self.src,
                    self.mo,
                    info,
                    tag,
                    d,
                    oct=octets,
                    **({"extra": extra} if tag == "R02" else {}),
                )
            self.record(
                tag,
                f,
                original,
                self.load("R01") if tag == "R02" else decode(f / "surface.n17", self.mo)[0],
            )
        for tag in ["R15", "R16"]:
            f = folder(tag)
            stage_file = f / "prepared.json"
            bakepath = f / "rebake.textures"
            if not stage_file.exists():
                print("preparing", tag, flush=True)
                high, low, ids, rows = shape(self.src, self.mo, tag == "R16")
                E.writer(f / "parts.csv", rows)
                init = f / "init.n17"
                save_model(init, low, self.mo, info, "R14" if tag == "R15" else "AR_source")
                base, _, _ = decode(init, self.mo)
                low = S.regroup(self.src, M.parts(base))
                backup(bakepath)
                bank, buf = gather(high, low, ids, f, self.fn, self.cfg["points"])
                buf["xy"], buf["ngrad"], buf["size"] = image_samples(bakepath, buf)
                buf["affine"], buf["target"] = pose_pack(high, low, buf, TRAIN)
                del buf["hi"], buf["hb"]
                write_npz(f / "samples.npz", **buf)
                del buf
                write_npz(f / "ids.npz", **{str(i): q for i, q in enumerate(ids)})
                save_model(f / "surface.n17", low, self.mo, bank, tag)
                chk = decode(f / "surface.n17", self.mo)[0]
                require(
                    all(
                        np.array_equal(p.faces, q.faces) and np.allclose(p.pos, q.pos)
                        for p, q in zip(M.parts(chk), M.parts(low))
                    ),
                    "unstable topology after export",
                )
                seal(
                    stage_file,
                    root,
                    [
                        init,
                        bakepath,
                        f / "samples.npz",
                        f / "ids.npz",
                        f / "parts.csv",
                        f / "coverage.csv",
                        f / "groups.csv",
                        f / "surface.n17",
                    ],
                )
            else:
                validated(stage_file, root)
            base = decode(f / "init.n17", self.mo)[0]
            if tag == "R15":
                dest = folder("R14")
                if not (dest / "record.json").exists():
                    shutil.copyfile(f / "init.n17", dest / "surface.n17")
                self.record("R14", dest, original, base)
            self.record(tag, f, bakepath, base, decode_check=True)
        picked = min(("R15", "R16"), key=lambda k: key(self.records[k]["val"]))
        lock = stage / "selected.json"
        choice = dict(
            tag=picked,
            initial=self.records[picked]["val"]["surface_sha"],
            policy="safety then worst val ROI then P99",
        )
        if lock.exists():
            require(choice == read(lock), "topology selection drift")
        else:
            save(lock, choice)
        self.selected = picked
        self.flat = self.load(picked)
        sf = folder(picked)
        with np.load(sf / "samples.npz", allow_pickle=False) as z:
            self.buf = dict(z)
        self.b = Bank(self.flat, self.buf, self.device)
        self.bake_bank = self.pair(picked)[1]
        self.bake_info = decode(self.pair(picked)[0], self.mo)[2]["bank"]
        return choice

    def teacher(self, tag):
        start = time.perf_counter()
        sc = self.load(tag)
        # The teacher sees only its distributed positions and its actual decoded BC5 maps.
        require(
            all(np.array_equal(a.faces, b.faces) for a, b in zip(M.parts(sc), M.parts(self.flat))),
            "teacher topology mismatch",
        )
        xy, _, _ = image_samples(self.pair(tag)[1], self.buf)
        self.b.set_teacher(sc, xy)
        sync(self.device)
        return time.perf_counter() - start

    def job(self, tag, kind, seed, folder=None, steps=None):
        folder = folder or self.root / "jobs" / tag
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "record.json").exists():
            self.records[tag] = validated(folder / "record.json", self.root)
            require(
                self.records[tag]["fit"]["steps"] == (steps or self.cfg["steps"])
                and self.records[tag]["fit"]["kind"] == kind
                and self.records[tag]["fit"]["seed"] == seed,
                "job mismatch",
            )
            return self.records[tag]
        print("START", tag, kind, seed, flush=True)
        cf = dict(self.cfg, steps=steps or self.cfg["steps"])
        token = [
            self.token,
            tag,
            kind,
            seed,
            self.selected,
            self.pilot["batch"],
            self.pilot["graph"],
            cf["steps"],
        ]
        if kind in ["KD2", "KD3"]:
            teacher = self.records["E1_" + str(seed)]["val"]
            token.extend([teacher["surface_sha"], teacher["texture_sha"]])
        model, extra = fit(self.b, kind, cf, seed, self.pilot, folder, token)
        start = time.perf_counter()
        pos = model.geo().detach().cpu().numpy()
        restored = S.regroup(self.src, M.deform(M.parts(self.flat), pos))
        exported = model.export()
        path = folder / "surface.n17"
        if model.explicit:
            bank = folder / "optimized.textures"
            desc = retexture(bank, self.bake_bank, exported, self.device)
            save_model(path, restored, self.mo, desc, tag)
        else:
            bank = self.bake_bank
            save_model(path, restored, self.mo, self.bake_info, tag, res=exported)
        decoded, net, _ = decode(path, self.mo)
        require(
            all(np.array_equal(a.faces, b.faces) for a, b in zip(M.parts(self.flat), M.parts(decoded))),
            "export changed topology",
        )
        extra["moved"] = int((coordinates(decoded) != coordinates(self.flat)).any(1).sum())
        extra["export_s"] = time.perf_counter() - start
        require(extra["moved"] > 0, "Q16 erased geometry update")
        if not model.explicit:
            require(net is not None and net.grid.count_nonzero(), "empty student")
        del model, exported
        return self.record(tag, folder, bank, self.flat, extra, decode_check=folder.parent.name == "smoke")

    def rebake(self, parent):
        tag = parent + "_rebake"
        folder = self.root / "jobs" / tag
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "record.json").exists():
            self.records[tag] = validated(folder / "record.json", self.root)
            return
        # Reapply the EXACT geometry section of the endpoint with a different texture bank.
        high, _, ids, _ = shape(self.src, self.mo, self.selected == "R16")
        with np.load(self.root / "stage" / self.selected / "ids.npz") as z:
            require(
                len(z.files) == len(ids) and all(np.array_equal(z[str(i)], q) for i, q in enumerate(ids)),
                "rebake source index drift",
            )
        low = self.load(parent)
        bank = folder / "rebake.textures"
        backup(bank)
        info = gather(high, low, ids, folder, self.fn, 0)
        meta, raw = C.unpack(self.pair(parent)[0])
        meta.update(tag=tag, bank=info)
        p = folder / "surface.n17"
        C.pack(p, meta, {k: C.freeze(v) for k, v in raw.items()})
        same = decode(p, self.mo)[0]
        require(
            np.array_equal(coordinates(low), coordinates(same))
            and np.array_equal(frames_np(low), frames_np(same)),
            "changed rebake geometry",
        )
        self.record(tag, folder, bank, self.flat)

    def finish(self, tags):
        result = []
        for tag in tags:
            v = self.records[tag]
            p, bank = self.pair(tag)
            rec = self.load(tag)
            flat = (
                self.load("R01")
                if tag in ("R01", "R02")
                else self.load(tag)
                if tag in ("R14", "R15", "R16")
                else self.flat
            )
            folder = self.root / "final" / tag
            folder.mkdir(parents=True, exist_ok=True)
            file = folder / "result.json"
            if file.exists():
                r = read(file)
                require(
                    r["surface_sha"] == v["val"]["surface_sha"]
                    and r["texture_sha"] == v["val"]["texture_sha"],
                    "final inputs changed",
                )
                result.append(r)
                continue
            scores = {}
            for split in ["legacy", "blind"]:
                scorefile = folder / split / "score.json"
                sc = (
                    read(scorefile)
                    if scorefile.exists()
                    else self.judge.score(p, bank, flat, folder / split, split)
                )
                require(
                    sc["surface_sha"] == v["val"]["surface_sha"]
                    and sc["texture_sha"] == v["val"]["texture_sha"],
                    "score drift",
                )
                scores[split] = sc
            a, c = scores["legacy"], scores["blind"]
            anim = animation(rec, flat, folder) if self.device == "cuda" else None
            passes = all(s["gate"]["strict_any_base"] for s in (a, c)) and not anim if a["formal"] else None
            item = dict(
                tag=tag,
                device=self.device,
                source=a["source_F"],
                draw=a["draw"],
                draw25=a["draw25"],
                package_B=a["package_B"],
                surface_sha=a["surface_sha"],
                texture_sha=a["texture_sha"],
                legacy_roi=a["worst_roi"],
                blind_roi=c["worst_roi"],
                val_roi=v["val"]["worst_roi"],
                blind_p99=c["p99"],
                historical_p99=a["p99"],
                over_41_frames=anim,
                strict=passes,
                strict_draw25=passes and a["draw25"],
                grid_B=a["grid_gpu_B"],
                load_decode_s=a["decode_and_verify_s"],
                upload_s=a["material_upload_s"],
                step_count=v["fit"].get("steps"),
                fit_s=v["fit"].get("train_s"),
                peak_B=v["fit"].get("peak_B"),
                frame_ms=(a["warm"] or {}).get("p50_ms"),
                p95_ms=(a["warm"] or {}).get("p95_ms"),
                worst_edge=min(q["edge_corr"] for sc in (a, c) for q in sc["frames"]),
                worst_color=max(q["albedo_mae_u8"] for sc in (a, c) for q in sc["frames"]),
            )
            save(file, item)
            result.append(item)
            E.writer(self.root / "summary.csv", result)
            print("FINAL", tag, item["strict_draw25"], flush=True)
        E.writer(self.root / "summary.csv", result)
        return result
