"""Train asset-specific NSC14 ablations. No renderer or ground truth is needed at decode."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import igl
import numpy as np
import torch
import torch.nn.functional as F

import mesh14 as M
import codec14 as C
from mesh14 import GS
from network14 import Surface, MODES, CONTROLS


def pbr_groups(scene, resolution):
    # Deduplicate shared sets, never choose a representative primitive for geometry.
    ids, representatives, mapping = {}, [], []
    for m in scene.materials:
        im = scene.images[m.base_img] if m.base_img is not None else None
        if not (m.is_pbr_8ch and im.width == im.height and im.width % resolution == 0
                and im.width >= resolution and m.alpha_mode == "OPAQUE"):
            mapping.append(-1)
            continue
        key = (m.base_img, m.normal_img, m.occ_img, m.mr_img, m.metallic_factor > 0)
        if key not in ids:
            ids[key] = len(ids)
            representatives.append(m.slot_id)
        mapping.append(ids[key])
    if not ids:
        raise ValueError("No opaque native PBR set at this resolution. Upscaling is forbidden.")
    return representatives, mapping


def targets(sc, representatives, r, device):
    data = torch.empty((len(representatives), r, r, 8), dtype=torch.uint8, device=device)
    for g, slot in enumerate(representatives):
        src = sc.build_slot_8ch_u8(slot)
        sc._img_cache.clear()
        if len(src) != r:
            # Downsample by powers of two in strips to limit host memory.
            if len(src) > 2048:
                while len(src) > r and len(src) > 2048:
                    size = len(src)//2
                    tmp = np.empty((size, size, 8), np.uint8)
                    for y in range(0, len(src), 512):
                        for x in range(0, len(src), 512):
                            tmp[y//2:y//2+256, x//2:x//2+256] = GS.downsample_8ch_target(
                                src[y:y+512, x:x+512], 256)
                    src = tmp
            src = GS.downsample_8ch_target(src, r)
        data[g].copy_(torch.from_numpy(src))
    return data


def teacher(sc, refined, x):
    points = []
    for original, p in zip(M.parts(sc), refined):
        if (p.mesh_id, p.prim_id) != (original.mesh_id, original.prim_id):
            raise ValueError("Primitive identity mismatch")
        _, _, target = igl.point_mesh_squared_distance(
            p.pos.astype("f8"), original.pos.astype("f8"), original.faces.astype("i8"))
        points.append(target.astype("f4"))
    radius = x["radius"]
    delta = (np.vstack(points)-x["pos"])/np.maximum(radius, 1e-20)
    return np.where(radius > 0, np.clip(delta, -1, 1), 0).astype("f4")


def unit_normal(tris):
    a, b, c = tris.unbind(1)
    return F.normalize(torch.linalg.cross(b-a, c-a, dim=1), dim=1, eps=1e-15)


def linear(x):
    return torch.where(x <= .04045, x/12.92, ((x+.055)/1.055).pow(2.4))


def light(n, pbr, lighting):
    # A differentiable two-light diffuse proxy. Evaluation uses independent PBR renders.
    ndl = (n @ lighting.T).clamp(min=0)
    albedo = linear(pbr[:, :3])
    return albedo[:, None, :] * (.18+.82*ndl[:, :, None]) * (.5+.5*pbr[:, None, 3:4])


def norm_or_zero(loss, param):
    v, = torch.autograd.grad(loss, param, retain_graph=True, allow_unused=True)
    return float(v.norm()) if v is not None else 0.


def train(net, x, target_delta, tex, opts, out):
    dev = opts.device
    uv, group, feat, pos, rad, faces, truth = [
        torch.as_tensor(v, device=dev) for v in (x["uv"], x["group"], x["feat"], x["pos"],
                                                x["radius"], x["faces"], target_delta)]
    movable = torch.where(rad[:, 0] > 0)[0]
    valid = torch.where((group[faces[:, 0]] >= 0) & (rad[faces].amax((1, 2)) > 0))[0]
    if not len(movable) or not len(valid):
        raise RuntimeError("No trainable faces")
    grids = [p for n, p in net.named_parameters() if "." not in n]
    heads = [p for n, p in net.named_parameters() if "." in n]
    opt = torch.optim.Adam([{"params": grids, "lr": .025}, {"params": heads, "lr": .003}])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, opts.steps, eta_min=.0003)
    # An independent random stream ensures identical minibatches across every ablation.
    rng = torch.Generator(device=dev).manual_seed(opts.seed+100)
    def draw(n, count):
        return torch.randint(n, (count,), device=dev, generator=rng)
    def sample(uvs, g):
        i, j = (uvs*opts.res).floor().long().remainder(opts.res).unbind(1)
        return tex[g, j, i].float()/255
    def predict(idx):
        return net.displacement(uv[idx], group[idx], feat[idx])
    lighting = F.normalize(torch.tensor([[.4, .8, .6], [-.8, .3, -.5]], device=dev), dim=1)
    channel_w = torch.tensor([2., 2., 2., .5, 1., 1., 1., .5], device=dev)
    ref_pos = pos+rad*truth
    logs = []
    started = time.perf_counter()
    for step in range(1, opts.steps+1):
        k = movable[draw(len(movable), max(128, opts.batch//4))]
        pred = predict(k)
        lg = F.smooth_l1_loss(pred, truth[k], beta=.08)
        # Native adjacent texels penalize blur. Include samples on every trained primitive.
        n = opts.batch//4
        h = valid[draw(len(valid), n)]
        tri = faces[h]
        rand = torch.rand((n, 2), generator=rng, device=dev)
        b = torch.sqrt(rand[:, :1])
        bary = torch.cat([1-b, b*(1-rand[:, 1:]), b*rand[:, 1:]], 1)
        surf_uv = (uv[tri]*bary[:, :, None]).sum(1)
        g = torch.cat([draw(len(tex), n), group[tri[:, 0]]])
        xy = torch.cat([torch.stack([draw(opts.res, n), draw(opts.res, n)], 1),
                        (surf_uv*opts.res).floor().long()])
        shift = F.one_hot(draw(2, len(g)), 2)
        v = (torch.cat((xy, xy+shift)).float()+.5)/opts.res
        sg = g.repeat(2)
        pbr, ref = net.material(v, sg), sample(v, sg)
        err = pbr-ref
        d = err[:len(g)]-err[len(g):]
        lm = (err.abs()*channel_w).mean() + opts.edge*(d.abs()*channel_w).mean()
        t = tri[:min(n, 512)]
        ids = t.flatten()
        p = (pos[ids]+rad[ids]*predict(ids)).reshape(-1, 3, 3)
        normals = unit_normal(p)
        source_n = unit_normal(ref_pos[t])
        base_n = unit_normal(pos[t])
        cosine = (normals*base_n).sum(1)
        fold = torch.relu(.15-cosine).mean()
        lg = lg + .08*(1-(normals*source_n).sum(1)).mean() + 2*fold
        # Only coupled lets a photometric error update the displacement head directly.
        subset = slice(n, n+len(t))
        lc = (light(normals, pbr[subset], lighting) -
              light(source_n, ref[subset], lighting)).abs().mean()
        total = lg + opts.material*lm
        if net.mode == "coupled":
            total = total + opts.photo*lc
        if step in {1, max(1, opts.steps//2), opts.steps} or (
                net.mode == "balanced" and step % 50 == 0):
            row = dict(step=step, gain=net.mat_gain, geo=float(lg.detach()), mat=float(lm.detach()),
                       photo=float(lc.detach()), fold=float(fold.detach()),
                       low_from_geo=norm_or_zero(lg, net.low),
                       low_from_mat=norm_or_zero(lm, net.low),
                       photo_to_geo=norm_or_zero(opts.photo*lc, net.geo[-1].weight)
                       if net.mode == "coupled" else 0.)
            if not all(math.isfinite(v) for v in row.values()):
                raise RuntimeError(f"Non-finite gradients: {row}")
            if net.mode == "balanced":
                # Apply only to the next material-to-grid VJP. Private detail/head gradients stay full.
                new = row["gain"] * row["low_from_geo"] / max(row["low_from_mat"]*opts.material, 1e-12)
                net.mat_gain = max(.005, min(1., new))
            if step in {1, max(1, opts.steps//2), opts.steps}:
                print(net.mode, row, flush=True)
            logs.append(row)
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        schedule.step()
    if dev == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter()-started
    dump(out / (net.mode+"-training.json"), {"seconds": seconds, "probes": logs})
    return seconds


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf8")


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lib", type=Path)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--ratio", type=float, default=.0625)
    p.add_argument("--permissive", action="store_true")
    p.add_argument("--max-faces", type=int, default=550000)
    p.add_argument("--res", type=int, default=1024, choices=(128, 256, 512, 1024, 2048, 4096))
    p.add_argument("--coarse", type=int, default=64)
    p.add_argument("--fine", type=int, default=256)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--edge", type=float, default=.35)
    p.add_argument("--material", type=float, default=1.)
    p.add_argument("--photo", type=float, default=.5)
    args = p.parse_args()
    if not (0 < args.ratio <= .1 and args.batch >= 16 and args.steps > 0
            and 0 < args.coarse <= args.fine <= args.res and args.width > 0):
        p.error("Check ratio, batch, steps or grid sizes")
    return args


def main():
    a = options()
    if a.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("This profile requires CUDA. Use --device cpu only for smoke testing.")
        print(torch.cuda.get_device_name(), float(torch.ones(16, device="cuda").sum()))
    mo = M.library(a.lib)
    sc = GS.load_glb_scene(a.input.stem, a.input)
    reps, mapping = pbr_groups(sc, a.res)
    meta, shared = C.scene_info(sc, mapping)
    base_data = M.encode_base(sc, mo, a.ratio, a.permissive)
    shared["base"] = C.freeze(base_data)
    base = M.decode_base(base_data, mo)
    nf = sum(len(p.faces) for p in M.parts(sc))
    nb = sum(len(p.faces) for p in base)
    print("triangles ref / far / mid / near:", nf, nb, nb*4, nb*16,
          "unique PBR grids:", len(reps), flush=True)
    if nb*16 > a.max_faces:
        raise RuntimeError("Face safety cap exceeded. Inspect simplification before increasing --max-faces.")
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError("Use a fresh run directory")
    plan = dict(args=vars(a), input_sha256=sc.file_sha256, python=platform.python_version(),
                torch=torch.__version__, gpu=torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
                library=str(mo.path), groups=reps, mapping=mapping, ref_faces=nf,
                lod_faces=[nb, nb*4, nb*16], ratio_actual=nb/nf, carrier_ok=nb/nf <= .1,
                base_sha256=hashlib.sha256(shared["base"]).hexdigest())
    dump(a.out/"run.json", plan)
    refined, x = M.carrier(base, mapping, 2)
    delta = teacher(sc, refined, x)
    tex = targets(sc, reps, a.res, a.device)
    rows = []
    for mode in a.modes:
        torch.manual_seed(a.seed)
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        cfg = dict(mode=mode, groups=len(reps), coarse=a.coarse, fine=a.fine, width=a.width)
        model = Surface(**cfg).to(a.device)
        seconds = train(model, x, delta, tex, a, a.out)
        peak = torch.cuda.max_memory_allocated() if a.device == "cuda" else 0
        for variant in ([mode, *CONTROLS] if mode == "sep" else [mode]):
            sections = {**shared, "net": C.freeze(model.packed(controls=variant in CONTROLS))}
            if variant == "disp8":
                sections["disp"] = C.qdisp(base, refined, delta)
            if variant == "full":
                sections["base"] = C.freeze(M.encode_base(sc, mo, 1))
            path = a.out / f"{variant}.n14"
            conf = dict(**meta, net={**cfg, "mode": variant}, resolution=a.res)
            sizes = C.pack(path, conf, sections)
            rows.append(dict(variant=variant, bytes=path.stat().st_size, **sizes,
                             train_seconds=round(seconds, 3) if variant == mode else None,
                             train_peak_cuda_alloc_B=peak if variant == mode else None))
            with (a.out/"sizes.csv").open("w", newline="", encoding="utf8") as fp:
                w = csv.DictWriter(fp, fieldnames=["variant", "bytes", "base", "net", "disp",
                                                  "rig", "aux", "meta", "header", "train_seconds",
                                                  "train_peak_cuda_alloc_B"])
                w.writeheader()
                w.writerows(rows)
        del model
    print("Wrote", len(rows), "bitstreams to", a.out)


if __name__ == "__main__":
    main()
