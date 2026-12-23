"""Independent two-stream decoder and paired renderer. Decode never accesses a source GLB."""

from asset17 import E, GS, M, OLD, Path, S, TEST, VAL, count, decode, digest_arrays, np, require, save
import time
import view15 as V
import render14 as R
import verify16 as audit
import views16 as views
from PIL import Image
import argparse


def load_pair(surface, bank, mo):
    start = time.perf_counter()
    rec, net, meta = decode(surface, mo)
    require(meta["bank"]["texture_B"] == bank.stat().st_size, "wrong bank length")
    archive = S.attach(rec, bank, meta["bank"])
    info = dict(
        tag=meta["tag"],
        draw=count(rec),
        asset=rec.name,
        mesh_stream_B=surface.stat().st_size,
        surface_sha=S.sha(surface),
        texture_B=bank.stat().st_size,
        texture_sha=meta["bank"]["texture_sha"],
        package_B=surface.stat().st_size + bank.stat().st_size,
        decode_and_verify_s=time.perf_counter() - start,
    )
    return rec, net, meta, archive, info


def upload(ren, rec, net, meta, cap):
    cfg, owned = audit.upload(ren, rec, cap)
    ren.prog["nsc15_layer"].value = -1
    grid = 0
    if net is not None:
        tex, grid = V.bind(ren, cfg, net, meta)
        owned.append(tex)
    ren.ctx.finish()
    return cfg, owned, grid


def table(gt, name, split):
    if split == "legacy":
        return [(k, views.POSE, cam, light) for k, (cam, light) in views.plan(name, gt[views.POSE]).items()]
    times = VAL if split == "val" else TEST
    items = []
    for j, t in enumerate(times):
        rig = R.PR.compute_camera_rig(gt[t])
        cam = rig["arm_closeup" if split == "val" else "head_grazing"]
        eye, target, fov = cam
        # Fixed oblique views, retargeted using GT bounds only.
        rot = 0.13 if split == "val" else -0.17
        m = np.array([[np.cos(rot), 0, np.sin(rot)], [0, 1, 0], [-np.sin(rot), 0, np.cos(rot)]], "f4")
        cam = (target + m @ (eye - target), target, fov)
        items.append((split + str(j), t, cam, "grazing_rim" if split == "blind" else "key_fill"))
    return items


class Judge:
    def __init__(self, src, mo, device, out):
        self.src = src
        self.mo = mo
        self.device = device
        self.out = out
        self.formal = device == "cuda"
        self.cap = 0 if self.formal else 384
        self.size = views.SIZE if self.formal else (384, 256)
        self.ren = audit.renderer(*self.size, device)
        self.plans = {}
        self.cache = out / "reference"
        self.cache.mkdir(exist_ok=True)

    def close(self):
        self.ren.ctx.release()

    def reference(self, split):
        if split in self.plans:
            return self.plans[split]
        poses = {"val": VAL, "blind": TEST, "legacy": (views.POSE,)}[split]
        src = self.src
        gt = {t: GS.evaluate_posed_primitives(src, t) for t in poses}
        plan = table(gt, src.name, split)
        r = self.ren
        cfg, owned, _ = upload(r, src, None, None, self.cap)
        manifest = []
        try:
            for key, t, cam, light in plan:
                a = R.frame(r, gt[t], cfg, src.materials, cam, light, "pbr")
                b = R.frame(r, gt[t], cfg, src.materials, cam, light, "color")
                box = R.crop_box(a)
                i, j, k, l = box
                require(
                    R.metrics(a, a)["valid"] and R.metrics(a[j:l, i:k], a[j:l, i:k])["valid"],
                    "empty GT or crop " + key,
                )
                np.save(self.cache / (key + ".npy"), np.stack((a, b)), allow_pickle=False)
                manifest.append(
                    dict(
                        view=key,
                        t=t,
                        eye=cam[0],
                        target=cam[1],
                        fov=cam[2],
                        light=light,
                        box=box,
                        sha=digest_arrays(pbr=a, albedo=b),
                    )
                )
                if self.formal:
                    Image.fromarray(a).save(self.cache / (key + ".png"), compress_level=1)
        finally:
            for obj in owned:
                obj.release()
        save(self.cache / (split + ".json"), manifest)
        self.plans[split] = plan
        return plan

    def score(self, path, bank, flat, folder, split):
        folder.mkdir(exist_ok=True, parents=True)
        plan = self.reference(split)
        rec, net, meta, archive, info = load_pair(path, bank, self.mo)
        r = self.ren
        frames = []
        timing = None
        changed = None
        try:
            t0 = time.perf_counter()
            cfg, owned, grid = upload(r, rec, net, meta, self.cap)
            upload_s = time.perf_counter() - t0
            try:
                current = None
                for key, t, cam, light in plan:
                    if current != t:
                        recp = GS.evaluate_posed_primitives(rec, t)
                        current = t
                    a, b = np.load(self.cache / (key + ".npy"), allow_pickle=False)
                    img = R.frame(r, recp, cfg, rec.materials, cam, light, "pbr")
                    color = R.frame(r, recp, cfg, rec.materials, cam, light, "color")
                    box = R.crop_box(a)
                    x, y, z, w = box
                    roi = R.metrics(a[y:w, x:z], img[y:w, x:z])
                    entry = dict(
                        view=key,
                        t=t,
                        box=box,
                        light=light,
                        roi_db=roi["psnr_db"],
                        roi_valid=roi["valid"],
                        roi_edge=roi["edge_corr"],
                        roi_sharp=roi["sharp_ratio"],
                        albedo_mae_u8=audit.albedo(b, color),
                        **R.metrics(a, img),
                    )
                    frames.append(entry)
                    for side, pixels in [("gt", a), ("rec", img)]:
                        Image.fromarray(pixels[y:w, x:z]).save(
                            folder / (key + "-" + side + "-roi.png"), compress_level=1
                        )
                    if self.formal:
                        Image.fromarray(img).save(folder / (key + ".png"), compress_level=1)
                    if key == "front_full":
                        if net is not None:
                            off = {s: dict(m, t0=m["t0"].tex) for s, m in cfg.items()}
                            r.prog["nsc15_layer"].value = -1
                            diff = R.frame(r, recp, off, rec.materials, cam, light, "pbr")
                            changed = int(np.any(img[:, :, :3] != diff[:, :, :3], axis=-1).sum())
                        if self.formal:
                            timing = V.draw_timing(r, recp, cfg, rec.materials, cam, light, 32)
            finally:
                for obj in owned:
                    obj.release()
        finally:
            archive.close()
        views.check_rows(frames, self.src.name if split == "legacy" else None)
        times = {"val": VAL, "legacy": OLD, "blind": TEST}[split]
        geo = S.pose_metrics(self.src, rec, flat, times, 100000 if self.formal else 2048)
        nf = count(self.src)
        ratio = count(rec) / nf
        gate = audit.quality(frames, geo, 0, ratio) if self.formal else None
        info.update(
            gate=gate,
            formal=self.formal,
            size=self.size,
            source_F=nf,
            draw25=count(rec) <= int(0.25 * nf),
            split=split,
            device=self.device,
            renderer=r.ctx.info["GL_RENDERER"],
            material_upload_s=upload_s,
            grid_gpu_B=grid,
            warm=timing,
            changed_pixels=changed,
            frames=frames,
            poses=geo,
            p99=max(r["p99"] for r in geo),
            worst_roi=min(r["roi_db"] for r in frames),
            safety=sum(r["reversed"] + r["degenerate"] for r in geo),
        )
        save(folder / "score.json", info)
        return info


def animation(rec, flat, folder):
    rows = []
    for j in range(41):
        t = j / 40
        a, b = [E.triangles(GS.evaluate_posed_primitives(s, t)) for s in [rec, flat]]
        require(np.array_equal(a[1], b[1]), "animation topology mismatch")
        p = E.area_vector(a)
        q = E.area_vector(b)
        eps = np.linalg.norm(np.ptp(a[0], axis=0)) ** 2 * 1.0e-14
        rows.append(
            dict(
                t=t,
                reversed=int(((p * q).sum(1) < 0).sum()),
                degenerate=int((np.linalg.norm(p, axis=1) <= eps).sum()),
            )
        )
    E.writer(folder / "animation.csv", rows)
    return sum(r["reversed"] + r["degenerate"] for r in rows)


def standalone(surface, bank, lib, device, out):
    rec, net, meta, archive, info = load_pair(surface, bank, M.library(lib))
    r = audit.renderer(384, 256, device)
    try:
        cfg, owned, grid = upload(r, rec, net, meta, 384 if device == "cpu" else 0)
        p = GS.evaluate_posed_primitives(rec, 0.0)
        cam = R.PR.compute_camera_rig(p)["front_full"]
        rgb = R.frame(r, p, cfg, rec.materials, cam, "key_fill", "pbr")
        require((rgb[:, :, 3] > 0).sum() > 100, "blank standalone")
        for t in owned:
            t.release()
        info["pixels_sha"] = digest_arrays(rgb=rgb)
        out.mkdir(exist_ok=True, parents=True)
        Image.fromarray(rgb).save(out / "standalone.png")
        save(out / "standalone.json", info)
    finally:
        archive.close()
        r.ctx.release()
    print("independent decode", info["tag"], info["package_B"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["surface", "bank", "lib", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    standalone(**vars(p.parse_args()))
