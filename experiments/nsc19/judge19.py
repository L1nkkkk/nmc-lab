"""New process audit. Decoder needs only model.n19 and meshoptimizer for reconstruction."""

from protocol19 import need, load, table, put, sha
from cage19 import reconstruct, morph, GS, M, C, G
from shader19 import renderer, upload, parity, R, V
from judge18 import views, Judge
from types import SimpleNamespace
from PIL import Image
import time
import numpy as np
import torch


def reference(src, root, device):
    # Same pose, camera, coverage and automatic ROI as 18b.
    judge = Judge(SimpleNamespace(size=views.SIZE, device=device, reps=12), src)
    try:
        note = judge.reference(root)
        put(root / "reference.json", note)
    finally:
        judge.close()


def decode(package, mo, device):
    before = time.perf_counter()
    meta, raw = C.unpack(package)
    need(meta["format"] == "NSC19-v1", "format")
    lo, hi = reconstruct(meta, raw, mo, device)
    need(G.count(hi) == G.count(lo) * (1 if meta["arm"] == "H" else 4), "draw count")
    for p in M.parts(hi):
        need(
            np.isfinite(p.pos).all() and np.isfinite(p.normals).all() and np.isfinite(p.tangents).all(),
            "invalid decode",
        )
    if device == "cuda":
        torch.cuda.synchronize()
    return meta, raw, lo, hi, time.perf_counter() - before


def camera(c):
    return (np.asarray(c["eye"], "f4"), np.asarray(c["target"], "f4"), float(c["fov"]))


def motion_records(stage, mo, lo, hi, raw, short):
    b0, _, flags = G.unpack(stage / "shape.n18", mo)
    flat = G.linear(b0)

    # Compare with pre-training Q16 geometry, including at the transitions.
    def weld(sc):
        exact = []
        off = 0
        for inst in sc.instances:
            for p in sc.primitives[inst.mesh_id]:
                k = np.c_[p.pos, p.joints, p.weights] if p.joints is not None else p.pos
                _, idx, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
                exact.append(idx[inv.ravel()] + off)
                off += len(k)
        return np.concatenate(exact)

    wl, wh = weld(b0), weld(flat)
    result = []
    for i in [0, 20, 40] if short else range(41):
        t = i / 40.0
        a, b = [GS.evaluate_posed_primitives(s, t) for s in (lo, hi)]
        for level in (0.0, 0.5, 1.0):
            p, f = G.E.triangles(morph(a, b, level))
            v, ix = G.pose(flat if level else b0, t)
            need(np.array_equal(f, ix), "topology mismatch")
            d = max(np.linalg.norm(np.ptp(v, axis=0)), 1e-12)
            orig = G.E.area_vector((v, ix))
            pred = G.E.area_vector((p, f))
            gap = np.linalg.norm(p - p[wh if level else wl], axis=1) / d
            cutoff = d * d * 1e-14
            bad = np.linalg.norm(pred, axis=1) <= cutoff
            known = np.linalg.norm(orig, axis=1) <= cutoff
            result.append(
                dict(
                    t=t,
                    g=level,
                    flips=int(((orig * pred).sum(1) < 0).sum()),
                    degenerate=int(bad.sum()),
                    new_degenerate=int((bad & ~known).sum()),
                    separated=int((gap > 1e-7).sum()),
                    gap_ppm=float(gap.max() * 1e6),
                )
            )
    return result


def err_delta(a, b, c, d):
    ok = (a[..., 3] > 0) | (b[..., 3] > 0) | (c[..., 3] > 0) | (d[..., 3] > 0)
    if not ok.any():
        return None
    v = (a[ok, :3].astype("f4") - b[ok, :3]) - (c[ok, :3].astype("f4") - d[ok, :3])
    return float(np.sqrt(np.square(v).mean(dtype="f8")))


def sequence(r, src, cfg, b, h, groups, cams, arm, short):
    # All crops/paths are locked by reference frames. Only source motion is subtracted.
    results = []
    plan = [0.0, 0.5, 1.0] if short else [0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0]
    key = "front_full"
    c = cams[key]
    cam = camera(c)
    l, u, right, bottom = c["box"]
    gt, owned = R.upload(r, src)

    def crop(x):
        return x[u:bottom, l:right].copy()

    prev = None
    for i, g in enumerate(plan):
        t = 0.413 + i * 0.01
        ref = crop(
            R.frame(r, GS.evaluate_posed_primitives(src, t), gt, src.materials, cam, "grazing_rim", "pbr")
        )
        old, new = [GS.evaluate_posed_primitives(x, t) for x in (b, h)]
        imgs = {}
        for val in set((0.0, 1.0, g)):
            for unit in groups.values():
                unit.set(val)
            p = morph(old, new, val, arm == "BC")
            imgs[val] = crop(R.frame(r, p, cfg, b.materials, cam, "grazing_rim", "pbr"))
        now = dict(fixed_low=imgs[0.0], fixed_high=imgs[1.0], transition=imgs[g])
        if prev is not None:
            for k, v in now.items():
                results.append(
                    dict(
                        frame=i,
                        pose=t,
                        g=g if k == "transition" else float(k == "fixed_high"),
                        path=k,
                        residual_rms=err_delta(v, prev[0][k], ref, prev[1]),
                        ref_px=int((ref[:, :, 3] > 0).sum()),
                    )
                )
        prev = (now, ref)
    for x in owned:
        x.release()
    return results


def audit(job, src, mo, path, stage, ref, cfg, device, pilot):
    f = path / "model.n19"
    fit = load(path / "fit.json")
    need(fit["sha"] == sha(f) and fit["job"] == job, "wrong stream")
    meta, q, b, h, elapsed = decode(f, mo, device)
    arm = job["arm"]
    full = arm == "H"
    need(meta["arm"] == arm, "unexpected arm")
    off = reconstruct(meta, q, mo, device, True)[1] if "predictor" in q else None
    cams = load(ref / "cameras.json")
    need(
        list(cams) == list(views.keys(src.name)) or set(cams) == set(views.keys(src.name)), "wrong camera set"
    )
    r = renderer(*views.SIZE, device)
    t = time.perf_counter()
    mc, owned, groups = upload(r, b, meta, q)
    r.ctx.finish()
    upload_s = time.perf_counter() - t
    equivalence = parity(r, groups, meta, q)
    table(path / "parity.csv", equivalence)
    low, high = [GS.evaluate_posed_primitives(s, 0.25) for s in (b, h)]
    tracks = (
        [("high", 1.0, high)]
        if full
        else [
            ("low", 0.0, low),
            ("mid", 0.5, morph(low, high, 0.5, arm == "BC")),
            ("high", 1.0, morph(low, high, 1.0, arm == "BC")),
        ]
    )
    if off is not None:
        tracks.append(("no_mlp", 1.0, GS.evaluate_posed_primitives(off, 0.25)))
    records = []
    switch = []
    times = []
    cached = {}
    for name, g, posed in tracks:
        for holder in groups.values():
            holder.set(g)
        for k, c in cams.items():
            if pilot and k != "front_full":
                continue
            cam = camera(c)
            l, u, right, bottom = c["box"]
            for ch in ("pbr", "color"):
                a = np.load(ref / f"{k}-{ch}.npy", mmap_mode="r", allow_pickle=False)
                y = R.frame(r, posed, mc, b.materials, cam, c["light"], ch)
                roi = y[u:bottom, l:right].copy()
                gt = a[u:bottom, l:right]
                fm = R.metrics(a, y)
                rm = R.metrics(gt, roi)
                records.append(
                    dict(
                        level=name,
                        g=g,
                        view=k,
                        channel=ch,
                        valid=int(fm["valid"] and rm["valid"]),
                        frame_db=float(fm["psnr_db"]),
                        edge_corr=float(fm["edge_corr"]),
                        iou=float(fm["iou"]),
                        roi_db=float(rm["psnr_db"]),
                        roi_edge=float(rm["edge_corr"]),
                        sharp_ratio=float(rm["sharp_ratio"]),
                        bias=float(rm["bias_max_u8"]),
                    )
                )
                if ch == "pbr":
                    Image.fromarray(roi).save(path / f"{name}-{k}.png", compress_level=1)
                    if name == "low":
                        cached[k] = roi
                    elif name == "high" and not full:
                        switch.append(dict(view=k, rms=err_delta(roi, cached[k], gt, gt)))
        if name in ("low", "high"):
            dt = V.draw_timing(
                r,
                posed,
                mc,
                b.materials,
                camera(cams["front_full"]),
                cams["front_full"]["light"],
                8 if pilot else 32,
            )
            times.append(
                dict(
                    level=name,
                    p50=dt["p50_ms"],
                    p95=dt["p95_ms"],
                    vertex_index_B=dt["uploaded_vertex_index_B"],
                )
            )
    if not full:
        table(path / "switch.csv", switch)
        table(path / "temporal.csv", sequence(r, src, mc, b, h, groups, cams, arm, pilot))
    table(path / "views.csv", records)
    table(path / "timing.csv", times)
    gpu = r.ctx.info["GL_RENDERER"]
    for x in owned:
        x.release()
    r.release()
    r.ctx.release()
    poses = cfg["test_poses"][:1] if pilot else cfg["test_poses"]
    geo = []
    for name, mesh in [("high", h)] + ([] if full else [("low", b)]) + ([("no_mlp", off)] if off else []):
        for v in G.geometry(src, mesh, poses, cfg["samples"]):
            geo.append(dict(level=name, **{k: float(x) for k, x in v.items()}))
    table(path / "surface.csv", geo)
    safety = [] if full else motion_records(stage, mo, b, h, q, pilot)
    if safety:
        table(path / "motion.csv", safety)
    m = [x for x in records if x["channel"] == "pbr" and x["level"] == "high"]
    z = [x for x in geo if x["level"] == "high"]
    roi = min(x["roi_db"] for x in m)
    edge = min(x["edge_corr"] for x in m)
    iou = min(x["iou"] for x in m)
    ppm = max(x["p99"] for x in z)
    angle = max(x["angle"] for x in z)
    gates = cfg["gates"]
    quality = (
        all(x["valid"] for x in m)
        and roi >= gates["roi_db"]
        and edge >= gates["edge"]
        and iou >= gates["iou"]
        and ppm <= gates["ppm"]
        and angle < gates["angle"]
    )
    result = dict(
        identity=fit["identity"],
        matched=fit["sha"],
        gpu=gpu,
        source_F=G.count(src),
        base_F=G.count(b),
        draw_F=G.count(h),
        high_roi_db=roi,
        high_edge=edge,
        high_iou=iou,
        p99=ppm,
        angle=angle,
        high_gate=bool(quality),
        motion_ok=all(not (z["flips"] or z["separated"] or z["new_degenerate"]) for z in safety)
        if safety
        else None,
        decode_s=elapsed,
        upload_s=upload_s,
        shader_max=max(x["max_abs"] for x in equivalence),
        gpu_high_p50_ms=times[-1]["p50"],
        gpu_high_p95_ms=times[-1]["p95"],
    )
    put(path / "audit.json", result)


def standalone(path, lib):
    # Does not import an external GLB or load a trainer checkpoint.
    meta, raw, b, h, elapsed = decode(path, M.library(lib), "cpu")
    print(
        dict(
            name=meta["name"],
            package_B=path.stat().st_size,
            base_F=G.count(b),
            draw_F=G.count(h),
            groups=len(meta["dims"]),
            seconds=elapsed,
        )
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--lib", required=True, type=Path)
    a = p.parse_args()
    standalone(a.file, a.lib)
