"""Build reference-independent streams. Jobs are isolated and restartable."""

from protocol19 import P, need, put, load, sha, table
import time, gc
import numpy as np
import torch
import geo18 as G
from geo18 import M, C, A, S
from cage19 import Cage, fresh
from shift19 import Truth, slots, inputs, Shift, grid_dims
from screen19 import Raster, Batch, losses


def prepare(src, mo, root, requested):
    caps = [x for x in P["caps"] if x >= requested]
    for cap in caps:
        try:
            note = G.build(CpuSeed(), src, mo, root, cap, "pn_safe")
            break
        except ValueError as e:
            if "no protected topology" not in str(e) or cap == caps[-1]:
                raise
    note["requested"] = requested
    put(root / "model.json", note)
    return note


class CpuSeed:
    device = "cpu"
    steps = 0


def rebake(src, mo, stage, code, tools):
    note = load(stage / "model.json")
    high, orig, ids = G.new_scene(src, mo, note["cap"], False)
    b, y, _ = G.unpack(stage / "shape.n18", mo)
    level = int(code == "high")
    dst = stage / code
    dst.mkdir(exist_ok=True)
    fn = A.U.compile_matcher(tools)
    keys, _ = slots(src)
    hs, bs, ps = map(M.parts, (high, orig, y if level else b))
    scales = np.array([src.materials[p.material_id].normal_scale for p in hs], "f4")
    records = []
    for k in sorted({entry[1] for entry in keys}):
        use = [i for i, p in enumerate(hs) if src.materials[p.material_id].normal_img == k]
        xy = src.decode_image_rgba(k)[:, :, :2].copy()
        src._img_cache.clear()
        if use:
            vs, fs, _ = A.U.buffers(hs, bs, ps, ids, [level] * len(hs), use)
            out, _, stats, total = A.U.match(fn, vs, fs, xy, scales, np.zeros(xy.shape[:2], "u1"))
            rec = dict(
                image=int(k),
                matched=int(stats[:, 5].sum()),
                uses=int(stats[:, 0].sum()),
                overlap=int(stats[:, 1].sum()),
                ambiguous=int(stats[:, 4].sum()),
            )
        else:
            out = xy
            rec = dict(image=int(k), matched=0, uses=0, overlap=0, ambiguous=0)
        np.save(dst / f"{k}.npy", out, allow_pickle=False)
        records.append(rec)
    table(dst / "rebake.csv", records)


def full(src, mo):
    base, ix, *_ = S.simplify(src, mo, 1.0, 0, False, False)
    meta, rig = S.metadata(src)
    octets = {str(i): A.oct_encode(p.normals[k]) for i, (p, k) in enumerate(zip(M.parts(src), ix))}
    return meta, dict(base=C.thaw(base), rig=C.thaw(rig), oct=octets)


def pack(path, meta, raw, src, mapping, dims, arm, trained):
    # Raw auxiliary images (alpha, blend, clearcoat, emission) remain owned by this package.
    keep = set()
    for mat, k in zip(src.materials, mapping):
        keep.update([mat.emissive_img, mat.clearcoat_img])
        if k < 0:
            keep.update([mat.base_img, mat.mr_img, mat.normal_img, mat.occ_img])
    keep.discard(None)
    aux = {"img" + str(i): np.frombuffer(src.images[i].raw_bytes, "u1") for i in sorted(keep)}
    native = [(src.images[k[0]].width, src.images[k[0]].height) for k in slots(src)[0]]
    info = dict(meta, format="NSC19-v1", arm=arm, mapping=mapping, dims=dims, native=native)
    sections = dict(raw, aux=aux, material=trained[0])
    if len(trained) == 2:
        sections["second"] = trained[1]
    sizes = C.pack(path, info, {k: C.freeze(v) for k, v in sections.items()})
    need(path.stat().st_size == sum(sizes.values()), "container byte sum")
    return dict(
        package_B=path.stat().st_size,
        mesh_B=sum(sizes.get(k, 0) for k in ("base", "flags", "oct", "predictor", "rig")),
        material_B=sizes["material"] + sizes.get("second", 0),
        aux_B=sizes["aux"],
        header_meta_B=sizes["meta"] + sizes["header"],
        bc7_B=sum(v.nbytes for d in trained for k, v in d.items() if k.startswith("g")),
        heads_B=sum(v.nbytes for d in trained for k, v in d.items() if not k.startswith("g")),
        predictor_B=sizes.get("predictor", 0),
        rig_B=sizes["rig"],
        sha=sha(path),
    )


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def finite(vals):
    need(np.isfinite(vals).all(), "non-finite optimization trace")


def probe(appearance, net, cage):
    ps = [net.head["W"], cage.delta, *list(cage.net.parameters())]
    grads = torch.autograd.grad(appearance, ps, retain_graph=True, allow_unused=True)

    def total(v):
        return sum(float(g.detach().norm()) for g in v if g is not None)

    return [total(grads[:1]), total(grads[1:2]), total(grads[2:])]


def sample_truth(t, n, gen):
    d = t.buf.device
    g = torch.randint(len(t.dims), (n,), device=d, generator=gen)
    # Emphasize mip zero while covering all five continuous intervals.
    uv = torch.rand((n, 2), device=d, generator=gen)
    lod = torch.rand(n, device=d, generator=gen) * 5
    lod[: n // 3] = 0
    lod[n // 3 : n // 2] = lod[n // 3 : n // 2].round()
    k = n // 5
    first = lod[-k:].floor().clamp_max(4)
    lod[-k:] = first
    g = torch.cat([g, g[-k:]])
    uv = torch.cat([uv, uv[-k:]])
    lod = torch.cat([lod, first + 1])
    level = torch.randint(2, (n,), device=d, generator=gen).float()
    level = torch.cat([level, level[-k:]])
    return (g, uv, lod, level), t.sample(g, uv, lod), k


@torch.no_grad()
def diagnostic(net, truth, phase, dev):
    # Observe the same addresses before and after compression. Never backpropagate
    # these values. For B/S these references are the respective baked inputs.
    gen = torch.Generator(device=dev).manual_seed(96143)
    uv = torch.rand(4096, 2, generator=gen, device=dev)
    groups = torch.arange(len(uv), device=dev) % len(truth.dims)
    result = []
    for j in range(11):
        lod = uv.new_full((len(uv),), j * 0.5)
        target = truth.sample(groups, uv, lod)
        low = net(groups, uv, lod, torch.zeros_like(lod))
        high = net(groups, uv, lod, torch.ones_like(lod))
        gap = (high - low).abs()
        result.append(
            dict(
                phase=phase,
                lod=j * 0.5,
                low_mse=float((target - low).square().mean()),
                high_mse=float((target - high).square().mean()),
                color_gap=float(gap[:, :3].mean()),
                normal_gap=float(gap[:, 4:6].mean()),
                rough_gap=float(gap[:, 6].mean()),
            )
        )
    return result


def checkpoint(p, state):
    tmp = p.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(p)


def fit_one(job, cfg, sc, stage, mo, meta, raw, dev, path, number, token):
    start = time.perf_counter()
    arm = job["arm"]
    coupled = arm in ("C", "D", "E", "F")
    changing = arm in ("D", "E", "F")
    seed = job["seed"]
    seed_all(seed)
    keys, mapping = slots(sc)
    bake = None
    if arm in ("B", "BC", "S"):
        bake = stage / ("high" if number else "low")
    truth = Truth(inputs(sc, keys, bake), dev)
    dims = grid_dims(truth.dims, job["rate"])
    net = Shift(dims, coupled, dev)
    net.init(truth)
    cage = None
    rate = cfg["lr"]
    groups = [
        dict(params=[net.grid], lr=rate["grid"]),
        dict(params=list(net.head.parameters()), lr=rate["head"]),
    ]
    if coupled:
        base = fresh(meta, raw, mo)
        cage = Cage(base, raw["flags"], raw["base"], dev, changing)
        high, _, _ = G.new_scene(sc, mo, load(stage / "model.json")["cap"], False)
        target = cage.targets(high)
        size = torch.cat([cage.size, cage.size[cage.edge[:, 0]]])[cage.idx].clamp_min(1e-8)
        raster = Raster(dev)
        batch = Batch(cage, sc, truth, mapping, raster, cfg["train_poses"], arm == "F")
        if changing:
            groups.extend(
                [
                    dict(params=[cage.delta], lr=rate["cage"]),
                    dict(params=list(cage.net.parameters()), lr=rate["geo"]),
                ]
            )
    opt = torch.optim.Adam(groups, foreach=False)
    ckpt = path / f"checkpoint-{number}.pt"
    initial = 0
    hist = []
    prior = 0.0
    dual = torch.zeros(4, device=dev)
    if ckpt.exists():
        s = torch.load(ckpt, map_location="cpu", weights_only=True)
        need(
            s["identity"] == token and s["job"] == job and s["cfg"] == cfg and s["number"] == number,
            "checkpoint identity",
        )
        initial = s["step"]
        hist = s["hist"]
        prior = s["seconds"]
        net.load_state_dict(s["material"])
        if cage is not None:
            cage.load_state_dict(s["geometry"])
        opt.load_state_dict(s["optimizer"])
        dual.copy_(s["dual"])
        del s
    warm = cfg["warm"]
    end = warm + cfg["steps"]
    logits = torch.tensor([1.0, 1.0, 1.0, 0.45, 1.4, 1.4, 0.85, 1.0], device=dev)
    limits = dual.new_tensor([cfg["train_limits"][k] for k in ("tail", "silhouette", "fold", "time")])
    zeros = dual.new_zeros(())
    gen = torch.Generator(device=dev)
    record = path / f"curve{number}.csv"
    for it in range(initial, end + cfg["refit"]):
        refit = it >= end
        if it == end:
            # No optimizer state from floating features survives the real block freeze.
            opt.zero_grad(set_to_none=True)
            del opt
            probes = diagnostic(net, truth, "float", dev)
            before = time.perf_counter()
            blocks = net.encode()
            enc_seconds = time.perf_counter() - before
            probes.extend(diagnostic(net, truth, "blocks", dev))
            if cage is not None:
                cage.requires_grad_(False)
            opt = torch.optim.Adam(net.head.parameters(), lr=rate["refit"], foreach=False)
        joint = coupled and it >= warm
        opt.zero_grad(set_to_none=True)
        # Per-step independent RNG streams keep matched D/E inputs identical after resume.
        gen.manual_seed(seed * 100000 + it)
        q, y, k = sample_truth(truth, cfg["texels"], gen)
        queries = [q]
        guard = contour = geo = photo = tail = aux = tm = valid = zeros
        block_seed = seed * 100000 + (it - warm) // cfg["refresh"]
        if joint:
            x, z, res = cage()
            if (it - warm) % cfg["refresh"] == 0 or it in (initial, end):
                batch.refresh(x, z, block_seed)
            obs_args, obs, guard, contour = batch.build(x, z, cfg["rays"], gen, arm == "D")
            queries.extend(obs_args)
            dist = ((z - target) / size * 1000).norm(dim=-1)
            geo = (torch.sqrt(dist.square() + 0.01) - 0.1).mean() + 0.05 * cage.delta.tanh().square().mean()
        count = [len(x[0]) for x in queries]
        pred = net(*(torch.cat(a) for a in zip(*queries))).split(count)
        err = pred[0] - y
        lw = logits
        if joint:
            # Preserve identity, not the exact original TS normal or roughness at each LOD.
            lw = logits * logits.new_tensor([1, 1, 1, 1, 0.08, 0.08, 0.2, 1])
        tex = (err.square() * lw).mean() + 0.5 * ((err[-k:] - err[-2 * k : -k]).square() * lw).mean()
        if joint:
            photo, tail, aux, tm, valid = losses(pred[1:], obs)
        risks = torch.stack([tail, contour, guard, tm])
        # Normalize limits in the controller; cap dual multipliers for infeasible budgets.
        vis = (
            photo + 0.15 * aux + (0.15 + dual[0]) * tail + (0.05 + dual[1]) * contour + (0.25 + dual[3]) * tm
        )
        obj = 8 * tex + vis + 0.018 * geo + (0.8 + dual[2]) * guard
        logging = it in (0, warm, end - 1, end, end + cfg["refit"] - 1) or (it + 1) % cfg["log_every"] == 0
        probe_step = changing and it in (warm, min(warm + 1, end - 1), end - 1)
        grads = probe(vis, net, cage) if probe_step else [0.0, 0.0, 0.0]
        obj.backward()
        if joint:
            with torch.no_grad():
                dual.add_(0.002 * (risks.detach() / limits - 1).clamp(-1, 4)).clamp_(0, 2.0)
        if changing and joint and not refit:
            torch.nn.utils.clip_grad_norm_(cage.parameters(), 0.5)
        torch.nn.utils.clip_grad_norm_(net.head.parameters(), 1.0)
        opt.step()
        if not refit:
            with torch.no_grad():
                net.grid.clamp_(-0.498, 0.498)
        if logging or probe_step:
            vals = (
                torch.stack([obj, tex, geo, photo, tail, aux, contour, guard, tm, valid, *dual])
                .detach()
                .tolist()
            )
            finite(vals + grads)
            need(not joint or vals[9] > 0.01, "insufficient visible correspondences")
            if dev == "cuda":
                torch.cuda.synchronize()
            item = dict(
                step=it + 1,
                phase="refit" if refit else ("warm" if it < warm else "fit"),
                seconds=prior + time.perf_counter() - start,
                probe=int(probe_step),
                appearance_head=grads[0],
                appearance_cage=grads[1],
                appearance_predictor=grads[2],
            )
            item.update(
                zip(
                    "loss tex geometry photo tail albedo_normal contour fold temporal valid dual_tail dual_contour dual_fold dual_time".split(),
                    vals,
                )
            )
            hist.append(item)
            table(record, hist)
            print(job["key"], number, it + 1, item["phase"], round(vals[0], 6), flush=True)
        if not refit and ((it + 1) % cfg["checkpoint"] == 0 or it + 1 == end):
            checkpoint(
                ckpt,
                dict(
                    identity=token,
                    job=job,
                    cfg=cfg,
                    number=number,
                    step=it + 1,
                    material=net.state_dict(),
                    geometry=cage.state_dict() if cage else None,
                    optimizer=opt.state_dict(),
                    hist=hist,
                    dual=dual,
                    seconds=prior + time.perf_counter() - start,
                ),
            )
    if changing:
        for key in ("appearance_head", "appearance_cage", "appearance_predictor"):
            can_flow = key == "appearance_head" or arm != "D"
            need((max(h[key] for h in hist) > 0) == can_flow, "gradient check " + key)
        raw["base"], raw["predictor"] = cage.export(raw["base"], mo)
    if coupled:
        raster.close()
    with torch.no_grad():
        for p in net.head.values():
            p.copy_(p.half().float())
        probes.extend(diagnostic(net, truth, "refit_fp16", dev))
        table(path / f"uv{number}.csv", probes)
    return (
        dims,
        net.export(blocks),
        dict(
            seconds=prior + time.perf_counter() - start,
            initial=initial,
            bc7_s=enc_seconds,
            final_step=hist[-1]["step"],
            last_loss=hist[-1]["loss"],
        ),
    )


def train(job, cfg, src, stage, mo, path, device, identity):
    start = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if job["arm"] == "H":
        meta, raw = full(src, mo)
    else:
        meta, raw = C.unpack(stage / "shape.n18")
    trained = []
    stats = []
    for i in range(2 if job["arm"] == "S" else 1):
        dims, data, note = fit_one(job, cfg, src, stage, mo, meta, raw, device, path, i, identity)
        stats.append(note)
        trained.append(data)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    mapping = slots(src)[1]
    sizes = pack(path / "model.n19", meta, raw, src, mapping, dims, job["arm"], trained)
    result = dict(
        job=job,
        stats=stats,
        identity=identity,
        seconds_this_session=time.perf_counter() - start,
        torch_peak_B=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        device=device,
        groups=len(dims),
        dims=dims,
        slots=mapping,
        **sizes,
    )
    put(path / "fit.json", result)
