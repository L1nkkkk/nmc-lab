"""Fixed source cameras and fixed crops. GPU timings include warmed drawing only."""

from common18 import *
from PIL import Image
import verify16 as audit
from verify16 import R, views, V
import bank18
import gc


def open_renderer(a):
    ren = audit.renderer(*a.size, a.device)
    ren.prog["nsc15_layer"].value = -1
    return ren


def texture_bytes(tex):
    w, h = tex.size
    size = 0
    while True:
        size += w * h * 4
        if w == 1 and h == 1:
            break
        w = max(1, w // 2)
        h = max(1, h // 2)
    return size


class Judge:
    def __init__(self, a, src):
        self.a = a
        self.src = src
        self.ren = open_renderer(a)
        self.gt = GS.evaluate_posed_primitives(src, views.POSE)
        self.plan = views.plan(src.name, self.gt)
        self.active = None
        self.owned = []

    def release(self):
        self.ren.ctx.finish()
        for obj in self.owned:
            obj.release()
        self.owned = []
        self.active = None

    def close(self):
        self.release()
        self.ren.ctx.release()

    def upload(self, rec, bank):
        key = str(bank) if bank else "GT"
        if key == self.active:
            return False
        self.release()
        start = time.perf_counter()
        if bank:
            bank18.attach(rec, bank)
        self.cfg, self.owned = R.upload(self.ren, rec)
        self.ren.ctx.finish()
        self.tex_s = time.perf_counter() - start
        self.active = key
        self.resident = sum(texture_bytes(tex) for tex in self.owned)
        rec._img_cache.clear()
        return True

    def draw(self, posed, sc, cam, light, mode):
        frame = R.frame(self.ren, posed, self.cfg, sc.materials, cam, light, mode)
        require(frame.shape == (self.a.size[1], self.a.size[0], 4), "wrong framebuffer size")
        return frame

    def time_draw(self, posed, sc):
        cam, light = self.plan["front_full"]
        if self.a.device == "cpu":
            return {"scope": "diagnostic_only", "raw_ms": []}
        return V.draw_timing(self.ren, posed, self.cfg, sc.materials, cam, light, self.a.reps)

    def reference(self, folder):
        self.upload(self.src, None)
        records = {}
        for key, (cam, light) in self.plan.items():
            for mode in ("pbr", "color"):
                frame = self.draw(self.gt, self.src, cam, light, mode)
                if mode == "pbr":
                    box = R.crop_box(frame)
                    records[key] = dict(box=box, eye=cam[0], target=cam[1], fov=float(cam[2]), light=light)
                l, t, r, b = box
                roi = frame[t:b, l:r]
                require(
                    R.metrics(frame, frame)["valid"] and R.metrics(roi, roi)["valid"],
                    "invalid reference " + key,
                )
                require(r - l == b - t == min(1024, *self.a.size), "invalid crop")
                np.save(folder / f"{key}-{mode}.npy", frame, allow_pickle=False)
                Image.fromarray(roi).save(folder / f"{key}-{mode}.png", compress_level=1)
        save(folder / "cameras.json", records)
        timing = self.time_draw(self.gt, self.src)
        save(folder / "draw.json", timing)
        return dict(
            asset=self.src.name,
            variant="B0",
            source_F=count(self.src),
            draw_F=count(self.src),
            glb_B=self.src.file_bytes,
            source_sha=self.src.file_sha256,
            views=len(records),
            gl=self.ren.ctx.info["GL_RENDERER"],
            upload_s=self.tex_s,
            rgba_mip_est_B=self.resident,
            p50_ms=timing.get("p50_ms"),
            p95_ms=timing.get("p95_ms"),
        )

    def evaluate(self, folder, rec, bank, ref, tag):
        fresh = self.upload(rec, bank)
        records = read(ref / "cameras.json")
        require(records.keys() == self.plan.keys(), "camera set changed")
        start = time.perf_counter()
        pos = GS.evaluate_posed_primitives(rec, views.POSE)
        pose_ms = 1000 * (time.perf_counter() - start)
        rows = []
        for key, (cam, light) in self.plan.items():
            l, t, r, b = records[key]["box"]
            for mode in ("pbr", "color"):
                x = np.load(ref / f"{key}-{mode}.npy", mmap_mode="r", allow_pickle=False)
                y = self.draw(pos, rec, cam, light, mode)
                cx = x[t:b, l:r]
                cy = y[t:b, l:r]
                fm = R.metrics(x, y)
                rm = R.metrics(cx, cy)
                good = bool(fm["valid"] and rm["valid"])
                rows.append(
                    dict(
                        variant=tag,
                        asset=rec.name,
                        view=key,
                        channel=mode,
                        valid=int(good),
                        x=l,
                        y=t,
                        w=r - l,
                        h=b - t,
                        frame_db=fm["psnr_db"],
                        edge_corr=fm["edge_corr"],
                        sharp=fm["sharp_ratio"],
                        iou=fm["iou"],
                        roi_db=rm["psnr_db"],
                        roi_iou=rm["iou"],
                        roi_edge=rm["edge_corr"],
                        roi_sharp=rm["sharp_ratio"],
                        mae_u8=audit.albedo(x, y) if fm["valid"] else None,
                        roi_mae_u8=audit.albedo(cx, cy) if good else None,
                    )
                )
                if mode == "pbr":
                    Image.fromarray(cy).save(folder / (key + ".png"), compress_level=1)
                    err = np.minimum(255, 4 * np.abs(cy[:, :, :3].astype("i2") - cx[:, :, :3])).astype("u1")
                    Image.fromarray(err).save(folder / (key + "-diff4.png"), compress_level=1)
                del x, y, cx, cy
        dump(folder / "views.csv", rows)
        timing = self.time_draw(pos, rec)
        save(folder / "draw.json", timing)
        pbr = [r for r in rows if r["channel"] == "pbr"]
        color = [r for r in rows if r["channel"] == "color"]
        require(len(rows) == 2 * len(self.plan), "incomplete images")
        return dict(
            valid=bool(all(x["valid"] for x in rows)),
            views=len(pbr),
            cpu_skin_ms=pose_ms,
            pbr_worst_db=min(r["roi_db"] for r in pbr),
            color_worst_db=min(r["roi_db"] for r in color),
            min_iou=min(r["iou"] for r in pbr),
            min_edge=min(r["edge_corr"] for r in pbr),
            upload_measured_here=fresh,
            bank_decode_png_upload_s=self.tex_s,
            rgba_mip_est_B=self.resident,
            vertex_index_B=timing.get("uploaded_vertex_index_B"),
            p50_ms=timing.get("p50_ms"),
            p95_ms=timing.get("p95_ms"),
        )
