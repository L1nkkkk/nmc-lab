"""Native-pixel paired PBR, clay, base color and isolated material inspection."""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path

import moderngl as gl
import numpy as np
from PIL import Image

import codec14 as C
from mesh14 import GS, library
from evaluate14 import writer, reference
import pbr_renderer as PR


# Pose .25. These world-space cameras are fixed independently of the candidate.
NEAR = {
    "Beast": {
        "hide": ([-.206, .580, .104], [-.521, .024, .77], 33),
        "horn": ([.041, .767, .295], [.436, .32, .736], 36),
        "fang": ([0, .48, -.465], [.38, -.06, -1.17], 45),
    },
    "Whirlwind": {
        "joint": ([198, 425, 145], [128, 23, 277], 29),
        "macro": ([192, 421, 152], [120, 16, 220], 16),
        "plate": ([194, 420, 144], [103, 62, 206], 23),
    }
}
PASS = {"pbr": 0, "clay": 1, "color": 2, "tex_only": 2, "geo_only": 0, "off": 0}


def cameras(name, posed):
    cams = PR.compute_camera_rig(posed)
    for k, (p, d, f) in NEAR.get(name.removesuffix("-4K"), {}).items():
        p = np.array(p, "f4")
        cams[k] = (p+np.array(d, "f4"), p, f)
    return cams


def renderer(w, h):
    ctx = gl.create_standalone_context(require=430, **({"backend": "egl"}
                                      if platform.system() == "Linux" else {}))
    original = PR.PBR_FRAG
    # Reuse exactly the same transform, coverage, alpha test and camera in each pass.
    PR.PBR_FRAG = original.replace("out vec4 fragColor;", "out vec4 fragColor; uniform int u_debug;")
    PR.PBR_FRAG = PR.PBR_FRAG.replace("fragColor = vec4(out_srgb, alpha);", """
        vec3 color_linear = clamp(albedo, 0., 1.);
        vec3 base = vec3(lin_to_srgb_1(color_linear.r), lin_to_srgb_1(color_linear.g),
                         lin_to_srgb_1(color_linear.b));
        float gray = 0.15 + 0.8 * max(0.0, dot(Ngeom, normalize(vec3(.55,.75,.55))));
        fragColor = vec4(u_debug==1 ? vec3(gray) : (u_debug==2 ? base : out_srgb), alpha);
    """)
    try:
        return PR.PBRSceneRenderer(ctx, w, h)
    finally:
        PR.PBR_FRAG = original


def upload(ren, scene, maps=None, mapping=None, aux=None):
    cache, cfg = {}, {}
    def put(k, img):
        cache[k] = ren.upload_raw_rgba_mip_texture(img)
        return cache[k]
    def raw(i):
        if i is None:
            return None
        if i not in cache:
            put(i, scene.decode_image_rgba(i))
            scene._img_cache.clear()
        return cache[i]
    for m in scene.materials:
        g = mapping[m.slot_id] if mapping is not None else -1
        if g >= 0:
            if (g, 0) not in cache:
                x = maps[g]
                b = np.full((*x.shape[:2], 4), 255, np.uint8)
                b[:, :, :3] = x[:, :, :3]
                put((g, 0), b)
                b[:, :, :2] = x[:, :, 4:6]
                b[:, :, 2] = 255
                put((g, 1), b)
                put((g, 2), x[:, :, [3, 6, 7]])
            t0, t1, t2 = [cache[(g, i)] for i in range(3)]
        else:
            t0 = raw(m.base_img)
            if t0 is None:
                t0 = put(("solid", m.slot_id), np.full((4, 4, 4), 255, np.uint8))
            t1 = raw(m.normal_img)
            t2 = None
            if m.mr_img is not None:
                if m.occ_img == m.mr_img:
                    t2 = raw(m.mr_img)
                else:
                    key = ("orm", m.occ_img, m.mr_img)
                    if key not in cache:
                        x = scene.decode_image_rgba(m.mr_img).copy()
                        x[:, :, 0] = 255 if m.occ_img is None else scene.decode_image_rgba(m.occ_img)[:, :, 0]
                        put(key, x)
                        scene._img_cache.clear()
                    t2 = cache[key]
        cfg[m.slot_id] = dict(mode=0, t0=t0, t1=t1, t2=t2, tex_em=raw(m.emissive_img),
                              tex_cc=raw(m.clearcoat_img), has_norm=t1 is not None, has_orm=t2 is not None)
    return cfg, list(cache.values())


def frame(ren, posed, cfg, mats, cam, light, mode):
    ren.prog["u_debug"].value = PASS[mode]
    gpu = ren.build_gpu_prims(posed)
    try:
        a = ren.render_frame(posed, gpu, cfg, mats, *cam, light_preset=light)
        error = ren.ctx.error
        if error != "GL_NO_ERROR":
            raise RuntimeError(error)
        return a
    finally:
        for v, i, vao in gpu:
            vao.release()
            v.release()
            i.release()


def metrics(ref, rec):
    """Exclude background. Compare gradients at identical coordinates, no registration."""
    a, b = ref[:, :, 3] > 0, rec[:, :, 3] > 0
    mask, shared = a | b, a & b
    n = int(mask.sum())
    if not n or not shared.any():
        return dict(fg_pixels=n, iou=0., valid=False, psnr_db=0., sharp_ratio=0.,
                    edge_corr=0., bias_max_u8=255.)
    diff = rec[:, :, :3].astype("f4")-ref[:, :, :3]
    mse = float(np.mean(np.square(diff[mask]), dtype="f8"))
    bias = np.abs(diff[shared].mean(0, dtype="f8")).max()
    a0, a1 = [np.einsum("ijk,k->ij", x[:, :, :3].astype("f4"),
              np.array([.2126, .7152, .0722], "f4")) for x in (ref, rec)]
    den, num, cross = 0., 0., 0.
    for ax in (0, 1):
        active = np.diff(shared.astype("i1"), axis=ax) == 0
        active &= shared[:-1] if ax == 0 else shared[:, :-1]
        g, h = np.diff(a0, axis=ax)[active], np.diff(a1, axis=ax)[active]
        den += float(np.sum(g*g, dtype="f8"))
        num += float(np.sum(h*h, dtype="f8"))
        cross += float(np.sum(g*h, dtype="f8"))
    return dict(fg_pixels=n, valid=bool(den > 1 and shared.mean() > .01),
                psnr_db=min(120., float(10*np.log10(255**2/max(mse, 1e-10)))),
                iou=float(shared.sum()/n), sharp_ratio=float(np.sqrt(num/max(den, 1e-12))),
                edge_corr=float(cross/max(np.sqrt(den*num), 1e-12)), bias_max_u8=float(bias))


def crop_box(ref):
    """Choose one detailed GT-only square. Never select or shift an ROI per method."""
    h, w = ref.shape[:2]
    s = min(w, h, 1024)
    y = ref[:, :, 1].astype("f4")
    m = ref[:, :, 3] > 0
    grad = np.abs(np.diff(y, axis=1))*(m[:, :-1] & m[:, 1:])
    best, box = -1, None
    for t in np.linspace(0, h-s, 7, dtype=int):
        for l in np.linspace(0, w-s, 11, dtype=int):
            val = grad[t:t+s, l:l+s-1].sum()
            if val > best:
                best, box = val, [int(l), int(t), int(l+s), int(t+s)]
    return box


def save(path, x):
    Image.fromarray(np.ascontiguousarray(x)).save(path, compress_level=3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--lib", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--views", nargs="+")
    p.add_argument("--passes", nargs="+", choices=tuple(PASS), default=list(PASS))
    p.add_argument("--modes", nargs="+")
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--height", type=int, default=2160)
    p.add_argument("--pose", type=float, default=.25)
    p.add_argument("--level", type=int, choices=(0, 1, 2), default=2)
    p.add_argument("--tag", default="gallery")
    a = p.parse_args()
    if a.width < 64 or a.height < 64:
        raise ValueError("Viewport too small")
    out = a.run/a.tag
    out.mkdir(exist_ok=False)
    mo = library(a.lib)
    src, run = reference(a.run, a.input)
    gt = GS.evaluate_posed_primitives(src, a.pose)
    cams = cameras(src.name, gt)
    custom = NEAR.get(src.name.removesuffix("-4K"), {})
    views = a.views or ["front_full", *(custom or ["arm_closeup", "leg_wing_closeup"])]
    light = {k: ("grazing_rim" if k in ("horn", "plate", "leg_wing_closeup") else "key_fill")
             for k in views}
    ren = renderer(a.width, a.height)
    gpu_name = ren.ctx.info["GL_RENDERER"]
    print(gpu_name, views, flush=True)
    src_cfg, src_textures = upload(ren, src)
    prefix = {"off": "pbr", "geo_only": "pbr", "tex_only": "color"}
    boxes, metrics_list, metadata = {}, [], {}
    for k in views:
        for what in sorted({prefix.get(m, m) for m in a.passes} | {"pbr"}):
            pic = frame(ren, gt, src_cfg, src.materials, cams[k], light[k], what)
            if what == "pbr":
                boxes[k] = crop_box(pic)
            save(out/f"{k}-{what}-ref.png", pic)
        for what in sorted({prefix.get(m, m) for m in a.passes}):
            with Image.open(out/f"{k}-{what}-ref.png") as img:
                img.crop(tuple(boxes[k])).save(out/f"{k}-{what}-ref-roi.png")
    for path in sorted(a.run.glob("*.n14")):
        if a.modes and path.stem not in a.modes:
            continue
        sc, maps, mapping, aux, stats = C.decode(path, mo, a.device, level=a.level)
        metadata[path.stem] = stats
        posed = GS.evaluate_posed_primitives(sc, a.pose)
        cfg, owned = upload(ren, sc, maps, mapping, aux)
        disabled = None
        if "off" in a.passes and path.stem not in ("flat", "full"):
            off = C.decode(path, mo, a.device, a.level, True, False)[0]
            disabled = GS.evaluate_posed_primitives(off, a.pose)
        for k in views:
            l, t, r, b = boxes[k]
            for what in a.passes:
                if what == "off" and disabled is None:
                    continue
                original = prefix.get(what, what)
                with Image.open(out/f"{k}-{original}-ref.png") as img:
                    ref = np.asarray(img)
                mesh = gt if what == "tex_only" else (disabled if what == "off" else posed)
                tex = src_cfg if what == "geo_only" else cfg
                rec = frame(ren, mesh, tex, sc.materials, cams[k], light[k], what)
                name = f"{k}-{what}-{path.stem}"
                save(out/f"{name}.png", rec)
                roi, test = ref[t:b, l:r], rec[t:b, l:r]
                save(out/f"{name}-roi.png", test)
                err = np.abs(roi[:, :, :3].astype("i2")-test[:, :, :3])
                save(out/f"{name}-err.png", np.minimum(255, err*4).astype("u1"))
                row = dict(mode=path.stem, view=k, channel=what, reference=original,
                           width=a.width, height=a.height, pose=a.pose, lod=stats["level"],
                           **metrics(ref, rec))
                row.update({"roi_"+key: val for key, val in metrics(roi, test).items()})
                row["screen_pass"] = bool(row["valid"] and row["roi_valid"] and row["iou"] >= .99
                    and row["psnr_db"] >= 28 and row["roi_psnr_db"] >= 28
                    and .9 <= row["roi_sharp_ratio"] <= 1.10 and row["roi_edge_corr"] >= .90
                    and (what not in ("color", "tex_only") or row["roi_bias_max_u8"] <= 3))
                metrics_list.append(row)
        for texture in owned:
            texture.release()
        print("rendered", path.stem, stats["faces"], flush=True)
        writer(out/"views.csv", metrics_list)
        manifest = dict(asset=src.name, gl=gpu_name, gt_faces=run["ref_faces"],
                        source=run["input_sha256"], texture_res=run["args"]["res"],
                        boxes=boxes, poses=a.pose, lighting=light, views=views, variants=metadata,
                        cameras={k: [cams[k][0].tolist(), cams[k][1].tolist(), cams[k][2]] for k in views},
                        rows=metrics_list)
        data = json.dumps(manifest, ensure_ascii=False, allow_nan=False)
        (out/"manifest.json").write_text(data, encoding="utf8")
        page = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
        (out/"index.html").write_text(page.replace("__MANIFEST__", data.replace("<", r"\u003c")),
                                     encoding="utf8")
    if not metrics_list:
        raise ValueError("No matching bitstreams")
    for texture in src_textures:
        texture.release()
    ren.release()


if __name__ == "__main__":
    main()
