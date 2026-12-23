"""GPU-resident animated surface fit. All optimization happens at encode time."""

from asset17 import E, J, M, TRAIN, limits, np, require, save, torch
from torch import nn
from torch.nn import functional as F
from network14 import lookup
from joint15 import unit, dot, light, area
import gc, time, os


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def basis_at(frames, tri, bary):
    return J.Frame.__new__(J.Frame).interpolate(frames, {"face": tri, "bary": bary})


def as_normal(basis, xy):
    xy = xy.clamp(-1, 1)
    z = (1 - dot(xy, xy)).clamp_min(1.0e-6).sqrt()
    return unit((basis * torch.cat((xy, z), 1)[:, :, None]).sum(1))


def coordinates(scene):
    return np.vstack([p.pos for p in M.parts(scene)])


def frames_np(scene):
    return np.vstack([np.c_[p.normals, p.tangents] for p in M.parts(scene)])


class Bank:
    def __init__(self, scene, buf, device):
        self.device = device
        self.scene = scene

        def to(x):
            return torch.as_tensor(x, device=device)

        self.d = {k: to(v) for k, v in buf.items() if k not in ("addr", "pix", "hi", "hb")}
        self.ids = to(np.flatnonzero(~buf["test"]))
        self.held = to(np.flatnonzero(buf["test"]))
        self.ng = int(buf["group"].max() + 1)
        require(len(self.ids) > 512 and len(self.held) > 100, "empty split")
        self.rest = to(coordinates(scene))
        self.rad = to(limits(scene))
        self.normal = to(frames_np(scene)[:, :3])
        ps = M.parts(scene)
        starts = np.cumsum([0] + [len(p.pos) for p in ps])
        self.faces = to(np.vstack([p.faces.astype("i8") + s for s, p in zip(starts, ps)]))
        self.uv = to(np.vstack([p.uv0 for p in ps]))
        a, b, c = self.uv[self.faces].unbind(1)
        e = b - a
        g = c - a
        det = e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]
        inv = torch.where(det.abs() > 1e-12, det.reciprocal(), 0.0)[:, None]
        self.du = e * inv
        self.dv = g * inv
        self.orig = area(self.rest, self.faces)
        self.safe = dot(self.orig, self.orig).clamp_min(1.0e-18)
        self.pose_scale = to(
            np.maximum(np.linalg.norm(np.ptp(buf["affine"][:, :, :, 3], axis=1), axis=1), 1e-6)
        )
        self.vertex_part = to(np.repeat(np.arange(len(ps)), np.diff(starts)))
        self.npart = len(ps)
        self.teacher = None
        self.mask_frac = float((self.rad > 0).float().mean())
        require(self.mask_frac > 0, "all vertices locked")
        print("resident uses", len(self.ids), "held", len(self.held), "movable", self.mask_frac, flush=True)

    def q16(self, pos):
        ix = self.vertex_part[:, None].expand(-1, 3)
        zero = pos.new_zeros(self.npart, 3)
        v = pos.detach()
        lo = zero.scatter_reduce(0, ix, v, "amin", include_self=False)[self.vertex_part]
        hi = zero.scatter_reduce(0, ix, v, "amax", include_self=False)[self.vertex_part]
        span = (hi - lo).clamp_min(1e-16)
        q = lo + ((v - lo) / span * 65535).round() * (span / 65535)
        return pos + (q - v)

    def frames(self, v):
        a, b, c = v[self.faces].unbind(1)
        e = b - a
        g = c - a
        fn = torch.linalg.cross(e, g)
        tang = e * self.dv[:, 1:] - g * self.du[:, 1:]
        bit = g * self.du[:, :1] - e * self.dv[:, :1]
        src = torch.cat([fn, tang, bit], 1)
        buf = src.new_zeros(len(v), 9)
        for k in self.faces.T:
            buf.index_add_(0, k, src)
        n, t, bt = buf.split(3, dim=1)
        n = unit(n)
        t = t - n * dot(n, t)
        axis = torch.zeros_like(n)
        axis[:, 0] = (n[:, 0].abs() < 0.9).float()
        axis[:, 1] = 1 - axis[:, 0]
        t = unit(torch.where(dot(t, t) > 1.0e-16, t, torch.linalg.cross(n, axis)))
        w = torch.where(dot(torch.linalg.cross(n, t), bt) < 0, -1.0, 1.0)
        ratio = dot(fn, self.orig) / self.safe
        return torch.cat((n, t, w), 1), F.relu(0.3 - ratio).square().mean()

    def set_teacher(self, teacher, xy):
        fr = torch.as_tensor(frames_np(teacher), device=self.device)
        n = []
        with torch.no_grad():
            for f, b, q in zip(
                self.d["face"].split(65536),
                self.d["bary"].split(65536),
                torch.as_tensor(xy, device=self.device).split(65536),
            ):
                basis, _ = basis_at(fr, f, b)
                n.append(as_normal(basis, q))
        self.teacher = (torch.as_tensor(coordinates(teacher), device=self.device), torch.cat(n))


class Model(nn.Module):
    def __init__(self, b, kind, cfg, seed):
        super().__init__()
        self.kind = kind
        self.explicit = kind in ("E0", "E1", "E1uv")
        self.joint = kind not in ("E0", "V0")
        self.b = b
        self.kd = kind if kind in ("KD2", "KD3") else ""
        torch.manual_seed(seed)
        self.delta = nn.Parameter(torch.zeros_like(b.rest))
        r = cfg["explicit"] if self.explicit else cfg["student"]
        dev = b.device
        self.grid = nn.Parameter(torch.randn(b.ng, r, r, 2 if self.explicit else 4, device=dev) * 0.006)
        if not self.explicit:
            self.head = nn.Linear(4, 4, device=dev)
            nn.init.eye_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def geo(self):
        b = self.b
        z = self.delta.tanh()
        d = dot(z, b.normal) * b.normal
        shift = d + 0.25 * (z - d)
        return b.q16(b.rest + b.rad * shift / shift.norm(dim=1, keepdim=True).clamp_min(1.0))

    def material(self, uv, g, w):
        if self.explicit:
            # Dense correction, folded into a native BC5 image at export.
            x = interp(self.grid, uv, g)
            return 0.45 * torch.tanh(x)
        x = lookup(self.grid, uv, g)
        y = self.head(x)
        return 0.45 * torch.tanh(y[:, :2] + w * y[:, 2:])

    def export(self):
        if self.explicit:
            return self.grid.detach().cpu().numpy()
        state = {
            "grid": (self.grid.detach().clamp(-1, 1) * 127).round().cpu().numpy().astype("i1"),
            "weight": self.head.weight.detach().cpu().numpy().astype("f2"),
            "bias": self.head.bias.detach().cpu().numpy().astype("f2"),
        }
        return state


def interp(table, uv, g):
    r = table.shape[1]
    p = uv * r - 0.5
    f = p.floor()
    x, y = f.long().unbind(1)
    s, t = (p - f).split(1, dim=1)
    i = torch.stack((x, x + 1, x, x + 1)).remainder(r)
    j = torch.stack((y, y, y + 1, y + 1)).remainder(r)
    a, b, c, d = table[g[None], j, i].unbind(0)
    return torch.lerp(torch.lerp(a, b, s), torch.lerp(c, d, s), t)


class Batch:
    def __init__(self, bank, count):
        self.b = bank
        self.count = count
        self.idx = torch.empty(count, dtype=torch.long, device=bank.device)
        self.pose = self.idx[:1].clone()
        self.noise = bank.rest.new_empty(count, 6)

    def sample(self, gen):
        self.idx.random_(len(self.b.ids), generator=gen)
        self.pose.random_(len(TRAIN), generator=gen)
        self.noise.normal_(generator=gen)


def evaluate(model, s, stop=None):
    """Same forward for stop/joint. Appearance-to-geometry is exclusively through TBN."""
    b = model.b
    d = b.d
    i = b.ids[s.idx]
    t = s.pose
    f = d["face"][i]
    w = d["bary"][i]
    uv = d["uv"][i]
    pos = model.geo()
    delta = pos - b.rest
    frames, fold = b.frames(pos)
    basis, hand = basis_at(frames, f, w)
    xy = d["xy"][i] + model.material(uv, d["group"][i], hand)
    allow = model.joint if stop is None else not stop
    gt = d["goal"][i]
    mat = d["mat"][i]
    L, V = unit(s.noise[:, :3]), unit(s.noise[:, 3:])
    L = torch.where(dot(gt, L) < 0, -L, L)
    V = torch.where(dot(gt, V) < 0, -V, V)
    shading_mat = mat
    if model.kind == "E1uv":
        # Same primal samples as E1. Locally hold rays fixed and open only normal/MR sampling.
        tri = pos[f]
        e1 = (tri[:, 1] - tri[:, 0]).detach()
        e2 = (tri[:, 2] - tri[:, 0]).detach()
        v1 = torch.linalg.cross(e2, V)
        v2 = torch.linalg.cross(V, e1)
        det = dot(e1, v1)
        good = (
            (det.abs() > 1e-10)
            & (dot(unit(torch.linalg.cross(e1, e2)), V).abs() > 0.12)
            & (w.min(1, keepdim=True).values > 0.03)
        )
        pull = ((tri.detach() - tri) * w[:, :, None]).sum(1)
        r = dot(pull, v1) / torch.where(good, det, 1.0)
        u = dot(pull, v2) / torch.where(good, det, 1.0)
        duv = (b.uv[f] * torch.cat((-r - u, r, u), 1)[:, :, None]).sum(1) * good.float()
        xy = d["xy"][i] + model.material(uv + duv, d["group"][i], hand)
        pix = duv * d["size"][i]
        xy = xy + (d["ngrad"][i] * pix[:, :, None]).sum(1)
        mr = mat[:, 3:] + (d["grad"][i, :, 3:] * pix[:, :, None]).sum(1)
        shading_mat = torch.cat((mat[:, :3], mr), 1)
    n = as_normal(basis if allow else basis.detach(), xy)
    rgb = light(n, shading_mat, L, V)
    target = light(gt, mat, L, V)
    ang = (1 - dot(n, gt)).mean()
    photo = (rgb - target).abs().mean()
    app = ang + 0.20 * photo
    # Animated matched surface alignment, with extra weight on unlit base color edges.
    af = d["affine"].index_select(0, t)[0]
    posed = af[:, :, 3] + (af[:, :, :3] * delta[:, None, :]).sum(2)
    hit = (posed[f] * w[:, :, None]).sum(1)
    err = (hit - d["target"][t, i]) * 1000 / b.pose_scale[t]
    robust = (err.square().sum(1) + 0.01).sqrt() - 0.1
    edges = d["grad"][i, :, :3].abs().sum((1, 2)).clamp_max(1.0)
    p0 = area(af[:, :, 3], b.faces)
    cur = area(posed, b.faces)
    danger = F.relu(0.3 - dot(cur, p0) / dot(p0, p0).clamp_min(1.0e-18)).square().mean()
    geom = (
        (robust * (1 + 2 * edges)).mean() * 0.035
        + 4 * (fold + danger)
        + 0.002 * model.delta.square().mean()
    )
    kd = ang.new_zeros(())
    if model.kd:
        tv, tn = b.teacher
        teacher = tn[i]
        kd = 0.15 * (rgb - light(teacher, mat, L, V)).abs().mean()
        if model.kd == "KD3":
            vloss = F.smooth_l1_loss(
                (pos - tv) / b.rad.clamp_min(1.0e-5), torch.zeros_like(pos), beta=0.1, reduction="none"
            )
            kd = kd + 0.35 * (1 - dot(n, teacher)).mean() + 0.03 * (vloss * (b.rad > 0)).mean()
    return torch.stack((geom + app + kd, geom, app, ang, photo, kd, fold, danger))


def parameters(m):
    return [m.delta], [p for p in m.parameters() if p is not m.delta]


def optimizers(m, cfg):
    g, a = parameters(m)
    return [
        torch.optim.Adam(params, lr=lr, fused=m.b.device == "cuda")
        for params, lr in zip([g, a], [cfg["geo_lr"], cfg["explicit_lr"] if m.explicit else cfg["mat_lr"]])
    ]


def step(m, opts):
    for params, opt in zip(parameters(m), opts):
        torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()


def contract(b, cfg):
    out = {}
    for kind in ("E0", "V0"):
        m = Model(b, kind, cfg, 17)
        batch = Batch(b, min(4096, len(b.ids)))
        batch.sample(torch.Generator(device=b.device).manual_seed(42))
        a = evaluate(m, batch, True)
        c = evaluate(m, batch, False)
        require(torch.isfinite(a).all() and torch.allclose(a, c, atol=2e-6, rtol=2e-5), "forward mismatch")
        gs = torch.autograd.grad(a[2], m.delta, allow_unused=True, retain_graph=True)[0]
        gj = torch.autograd.grad(c[2], m.delta, retain_graph=True)[0]
        gm = torch.autograd.grad(a[2], m.grid, retain_graph=True)[0]
        require(
            (gs is None or not gs.count_nonzero()) and 0 < gj.norm() < 1.0e8 and 0 < gm.norm() < 1.0e8,
            "gradient isolation",
        )
        finals = []
        for scale in [1.0, 1.0e4]:
            opt = optimizers(m, cfg)
            m.zero_grad(set_to_none=True)
            with torch.no_grad():
                m.delta.zero_()
            loss = evaluate(m, batch, True)
            (loss[1] + scale * loss[2]).backward()
            torch.nn.utils.clip_grad_norm_(parameters(m)[0], 1.0)
            torch.nn.utils.clip_grad_norm_(parameters(m)[1], 1.0)
            opt[0].step()
            finals.append(m.delta.detach().clone())
        require(torch.allclose(*finals, atol=1.0e-5, rtol=0.001), "coupled clipping")
        out[kind] = dict(
            stop=0.0,
            joint=float(gj.norm()),
            material=float(gm.norm()),
            max_step_diff=float((finals[0] - finals[1]).abs().max()),
        )
    return out


class Engine:
    """Capture forward + backward only. Batch generation and optimizer state stay resumable."""

    def __init__(self, b, kind, cfg, seed, batch, graph):
        self.b = b
        self.kind = kind
        self.model = m = Model(b, kind, cfg, seed)
        self.opts = optimizers(m, cfg)
        self.s = Batch(b, batch)
        self.rng = torch.Generator(device=b.device).manual_seed(seed + 104729)
        self.graph = None
        if graph:
            require(b.device == "cuda", "graphs need CUDA")
            original = self.rng.get_state()
            self.s.sample(self.rng)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    gold = self.backward()
                grad = m.delta.grad.detach().clone()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            m.zero_grad(set_to_none=True)
            with torch.cuda.graph(self.graph, stream=stream):
                self.static = evaluate(m, self.s)
                self.static[0].backward()
            self.graph.replay()
            require(
                torch.allclose(gold, self.static, atol=2.0e-5, rtol=0.001)
                and (m.delta.grad - grad).norm() <= 0.005 * grad.norm() + 1e-5,
                "CUDA graph parity",
            )
            self.graph.replay()
            require(
                (m.delta.grad - grad).norm() <= 0.005 * grad.norm() + 1.0e-5, "graph gradient accumulation"
            )
            self.rng.set_state(original)

    def backward(self):
        self.model.zero_grad(set_to_none=True)
        vals = evaluate(self.model, self.s)
        vals[0].backward()
        return vals.detach()

    def go(self):
        self.s.sample(self.rng)
        if self.graph:
            self.graph.replay()
            loss = self.static.detach()
        else:
            loss = self.backward()
        step(self.model, self.opts)
        return loss

    def snapshot(self, path, at, seconds, token, history):
        tmp = path.with_suffix(".progress")
        torch.save(
            dict(
                model=self.model.state_dict(),
                optim=[v.state_dict() for v in self.opts],
                rng=self.rng.get_state(),
                at=at,
                seconds=seconds,
                token=token,
                history=history,
            ),
            tmp,
        )
        os.replace(tmp, path)

    def resume(self, path, token):
        x = torch.load(path, map_location="cpu", weights_only=True)
        require(x["token"] == token, "different run fingerprint")
        self.model.load_state_dict(x["model"])
        for opt, state in zip(self.opts, x["optim"]):
            opt.load_state_dict(state)
        self.rng.set_state(x["rng"])
        return x["at"], x["seconds"], x["history"]


def pilot(b, cfg):
    """Tune at fixed quality settings. Do not change batch silently between comparisons."""
    graph = cfg["graphs"] and b.device == "cuda"
    rows = []

    def measure(n, kind, graph):
        if b.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        e = Engine(b, kind, cfg, 17, n, graph)
        for _ in range(cfg["warm"]):
            e.go()
        sync(b.device)
        t = time.perf_counter()
        for _ in range(cfg["probe"]):
            val = e.go()
        sync(b.device)
        dt = time.perf_counter() - t
        require(torch.isfinite(val).all() and e.model.delta.detach().abs().max() > 0, "pilot failed")
        free, total = torch.cuda.mem_get_info() if b.device == "cuda" else (1, 1)
        return dict(
            batch=n,
            kind=kind,
            graph=graph,
            ms=dt * 1000 / cfg["probe"],
            peak_B=torch.cuda.max_memory_allocated() if b.device == "cuda" else 0,
            free_B=free,
            usable=b.device != "cuda" or free >= max(2 << 30, total * 0.15),
        )

    candidates = []
    for n in cfg["batches"]:
        if b.device == "cuda" and n > len(b.ids) * 2 and candidates:
            break
        try:
            rates = []
            for k in ["E1", "V1"]:
                row = measure(n, k, graph)
                rows.append(row)
                print("pilot", row, flush=True)
                if not row["usable"]:
                    break
                rates.append(n * 1000 / row["ms"])
            if len(rates) < 2:
                break
            candidates.append((min(rates), n))
        except torch.cuda.OutOfMemoryError:
            rows.append(dict(batch=n, oom=True))
            break
    gc.collect()
    if b.device == "cuda":
        torch.cuda.empty_cache()
    require(candidates, "insufficient CUDA headroom for smallest batch")
    fastest = max(x[0] for x in candidates)
    chosen = min(n for speed, n in candidates if speed >= 0.94 * fastest)
    return dict(batch=chosen, graph=graph, measurements=rows)


def fit(b, kind, cfg, seed, pilot, folder, token):
    path = folder / "latest.pt"
    if b.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    e = Engine(b, kind, cfg, seed, pilot["batch"], pilot["graph"])
    start, seconds, rows = e.resume(path, token) if path.exists() else (0, 0.0, [])
    require(start <= cfg["steps"], "out-of-range checkpoint")
    sync(b.device)
    for i in range(start, cfg["steps"], cfg["save_every"]):
        j = min(i + cfg["save_every"], cfg["steps"])
        acc = b.rest.new_zeros(8)
        t = time.perf_counter()
        for _ in range(i, j):
            acc.add_(e.go())
        sync(b.device)
        dt = time.perf_counter() - t
        seconds += dt
        vals = (acc / (j - i)).tolist()
        require(
            np.isfinite(vals).all() and all(torch.isfinite(p).all() for p in e.model.parameters()),
            "nonfinite optimizer output, keeping previous checkpoint",
        )
        rows.append(
            dict(
                step=j,
                ms=1000 * dt / (j - i),
                samples_s=pilot["batch"] * (j - i) / dt,
                peak_B=torch.cuda.max_memory_allocated() if b.device == "cuda" else 0,
                **dict(
                    zip(
                        ["loss", "shape", "appearance", "angle", "photo", "distill", "fold", "posed_fold"],
                        vals,
                    )
                ),
            )
        )
        e.snapshot(path, j, seconds, token, rows)
        E.writer(folder / "curve.csv", rows)
        save(folder / "progress.json", dict(steps=j, goal=cfg["steps"], seconds=seconds, last=rows[-1]))
        print(folder.name, j, round(seconds, 2), "s", round(rows[-1]["samples_s"]), "samples/s", flush=True)
    if kind in ("KD2", "KD3"):
        require(max(r["distill"] for r in rows) > 0, "inactive KD")
    return e.model, dict(
        train_s=seconds,
        steps=cfg["steps"],
        seed=seed,
        kind=kind,
        peak_B=max(r["peak_B"] for r in rows),
        batch=pilot["batch"],
        graph=pilot["graph"],
        tail=rows[-1],
    )


def pixel_probe(b, scene, xy, ngrad):
    """Fixed-ray local derivative. Single triangles, linearized texture footprints, no AA."""
    d = b.d
    dev = b.device
    ids = b.ids[torch.linspace(0, len(b.ids) - 1, min(65536, len(b.ids)), device=b.device).long()]
    pos = torch.as_tensor(coordinates(scene), device=dev).requires_grad_()
    nf = torch.as_tensor(ngrad, device=dev)[ids]
    xy = torch.as_tensor(xy, device=dev)[ids]
    f = d["face"][ids]
    w = d["bary"][ids]
    tri = pos[f]
    ref = (tri.detach() * w[:, :, None]).sum(1)
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    n = unit(torch.linalg.cross(e1, e2)).detach()
    ray = unit(n + 0.23 * torch.roll(n, 1, 1))
    eye = ref + ray * b.rest.std().detach().clamp_min(1.0e-4)
    # Perspective ray intersection differential at this same camera pixel.
    pull = ((tri.detach() - tri) * w[:, :, None]).sum(1)
    v1 = torch.linalg.cross(e2.detach(), ray)
    v2 = torch.linalg.cross(ray, e1.detach())
    det = dot(e1.detach(), v1)
    good = (det.abs() > 1e-9) & (w.min(1, keepdim=True).values > 0.03)
    denom = torch.where(good, det, 1.0)
    r = dot(pull, v1) / denom
    s = dot(pull, v2) / denom
    dw = torch.cat((-r - s, r, s), 1) * good.float()
    duv = (b.uv[f] * dw[:, :, None]).sum(1) * d["size"][ids]
    frames, _ = b.frames(pos)
    basis, _ = basis_at(frames, f, w + dw)
    shifted = (tri * (w + dw)[:, :, None]).sum(1)
    tangent_xy = xy + (nf * duv[:, :, None]).sum(1)
    m = d["mat"][ids]
    # Do not allow albedo to leak into the isolated ORM path.
    grad = d["grad"][ids]
    coeff = torch.cat((m[:, :3], m[:, 3:] + (grad[:, :, 3:] * duv[:, :, None]).sum(1)), 1)
    view = unit(eye - shifted)
    gt = d["goal"][ids]
    lum = unit(gt + 0.37 * torch.roll(gt, 1, 1))
    target = light(gt, m, lum, ray).detach()

    def field(x, on):
        return x if on else x.detach()

    def gradloss(channels, mask):
        norm = as_normal(field(basis, "t" in channels), field(tangent_xy, "u" in channels))
        out = light(norm, field(coeff, "u" in channels), lum, field(view, "v" in channels))
        loss = ((out - target).square().mean(1) * mask).sum() / mask.sum().clamp_min(1)
        return torch.autograd.grad(loss, pos, retain_graph=True)[0].flatten()

    contrast = grad[:, :, :3].abs().sum((1, 2))
    detail = grad[:, :, 3:].abs().sum((1, 2)) + nf.abs().sum((1, 2))
    subset = (contrast <= 0.04) & (detail >= 0.05)
    result = {}
    for name, mask in [("interior", good[:, 0]), ("flat_albedo_detail", good[:, 0] & subset)]:
        if not mask.any():
            continue
        a, c, v, total = [gradloss(ch, mask.float()) for ch in ("t", "u", "v", "tuv")]
        den = a.norm() + c.norm() + v.norm()
        residual = float((total - a - c - v).norm() / den.clamp_min(1.0e-12))
        require(np.isfinite(residual) and residual < 0.005, "local derivative closure")
        result[name] = dict(
            uses=int(mask.sum()),
            tbn=float(a.norm()),
            uv=float(c.norm()),
            view=float(v.norm()),
            relative_residual=residual,
            cosine=float(F.cosine_similarity(a, c, dim=0)) if min(a.norm(), c.norm()) > 1e-12 else None,
        )
    require("interior" in result, "no probe samples")
    return result
