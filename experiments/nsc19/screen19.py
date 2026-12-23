"""Sampled differentiable deferred shading. GL handles hard visibility only."""

from protocol19 import need
from cage19 import GS, M, G, Rig, area, norm, dot, cross

from render14 import PR
import moderngl as gl
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, binary_erosion

VS = """#version 430
in vec3 xyz;
uniform mat4 vp;
void main(){gl_Position=vp*vec4(xyz,1.0);}
"""
FS = """#version 430
uniform int offset_id;
out float face_id;
void main(){face_id=float(gl_PrimitiveID+offset_id+1);}
"""


class Raster:
    def __init__(self, device, side=512):
        import platform

        self.ctx = ctx = gl.create_standalone_context(
            require=430, **({"backend": "egl"} if platform.system() == "Linux" else {})
        )
        if device == "cuda":
            need("5060 ti" in ctx.info["GL_RENDERER"].lower(), "wrong training GL device")
        self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.side = side
        self.fbo = ctx.simple_framebuffer((side, side), components=1, dtype="f4")
        ctx.enable(gl.DEPTH_TEST)
        self.device = device

    def render(self, xyz, surface, vp):
        self.fbo.use()
        self.fbo.clear()
        self.prog["vp"].write(np.ascontiguousarray(vp.T, "f4").tobytes())
        v = self.ctx.buffer(np.ascontiguousarray(xyz, "f4").tobytes())
        try:
            for ix, start, double in surface.draws:
                if double:
                    self.ctx.disable(gl.CULL_FACE)
                else:
                    self.ctx.enable(gl.CULL_FACE)
                self.prog["offset_id"].value = start
                ib = self.ctx.buffer(ix)
                vao = self.ctx.vertex_array(self.prog, [(v, "3f", "xyz")], index_buffer=ib)
                try:
                    vao.render(gl.TRIANGLES)
                finally:
                    vao.release()
                    ib.release()
        finally:
            v.release()
        a = np.frombuffer(self.fbo.read(components=1, dtype="f4"), np.float32).reshape(self.side, self.side)
        return a.astype("i4") - 1  # Lower left convention throughout.

    def close(self):
        self.prog.release()
        self.fbo.release()
        self.ctx.release()


class Surface:
    def __init__(self, sc, mapping, device):
        self.draws = []
        groups = []
        mats = []
        faces = []
        off = n = 0
        for inst in sc.instances:
            for p in sc.primitives[inst.mesh_id]:
                m = p.material_id
                f = np.ascontiguousarray(p.faces.astype("i8") + off, "<u4")
                off += len(p.pos)
                if mapping[m] < 0:
                    continue
                self.draws.append((f.tobytes(), n, sc.materials[m].double_sided))
                faces.append(f)
                groups.extend([mapping[m]] * len(f))
                mats.extend([m] * len(f))
                n += len(f)
        self.group = torch.tensor(groups, device=device)
        self.mat = torch.tensor(mats, device=device)
        self.f = torch.tensor(np.vstack(faces).astype("i8"), device=device)
        self.factors = torch.tensor(
            np.array(
                [
                    [
                        *m.base_color_factor[:3],
                        m.normal_scale,
                        m.roughness_factor,
                        m.metallic_factor,
                        m.occlusion_strength,
                    ]
                    for m in sc.materials
                ]
            ),
            device=device,
            dtype=torch.float32,
        )
        self.sc = sc


def clip(x, vp):
    return x @ vp[:, :3].T + vp[:, 3]


def safe(x, eps=1e-10):
    return torch.where(x < 0, -x.abs().clamp_min(eps), x.abs().clamp_min(eps))


def project(tri, uv, vp, size):
    # Barycentrics at a pixel center and its +x,+y neighbors. Solve in homogeneous
    # coordinates to keep perspective correction and derivatives through positions.
    v = clip(tri, vp)
    px = uv[:, None, :] + uv.new_tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    q = v[:, None, :, :2] - (2 * px[:, :, None, :] / size - 1) * v[:, None, :, 3:]
    b = cross(q[..., 0], q[..., 1])
    return b / safe(b.sum(-1, keepdim=True))


def pixels(attr, surface, face, xy, vp, size, dims):
    tri = attr[surface.f[face]]
    w = project(tri[:, :, :3], xy, vp, size)
    # Keep stale visibility bounded between refreshes.
    ok = (w[:, 0].amin(1) > -0.05) & (w[:, 0].amax(1) < 1.05)
    w = w.clamp(-2, 3)
    p = (w[:, 0, :, None] * tri).sum(1)
    g = surface.group[face]
    duv = (w[:, 1:] - w[:, :1]) @ tri[:, :, 10:]
    width = (duv * dims[g, None]).square().sum(-1).amax(1).clamp_min(1.0)
    lod = (0.5 * torch.log2(width)).clamp(0, 5).detach()
    return p, g, lod, surface.factors[surface.mat[face]], ok


def shade(p, q, f, eye, lights):
    n = norm(p[:, 3:6])
    t = p[:, 6:9]
    t = norm(t - n * dot(n, t))
    b = cross(n, t) * torch.where(p[:, 9:10] < 0, -1.0, 1.0)
    xy = (q[:, 4:6] * 2 - 1) * f[:, 3:4]
    N = norm(t * xy[:, :1] + b * xy[:, 1:] + n * (1 - dot(xy, xy)).clamp_min(1e-6).sqrt())
    v = norm(eye - p[:, :3])
    rgb = q[:, :3]
    albedo = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4)) * f[:, :3]
    occ = 1 + (q[:, 3:4] - 1) * f[:, 6:7]
    r = q[:, 6:7] * f[:, 4:5]
    metal = q[:, 7:8] * f[:, 5:6]
    nv = dot(N, v).clamp_min(1e-4)
    k = (r + 1).square() / 8
    a2 = r.square().clamp_min(0.002).square()
    f0 = 0.04 + (albedo - 0.04) * metal
    col = albedo * occ * lights[-1]
    for L, energy in zip(lights[:4:2], lights[1:4:2]):
        L = norm(L)
        h = norm(L + v)
        nl = dot(N, L).clamp_min(0)
        nh = dot(N, h).clamp_min(0)
        D = a2 / (torch.pi * (nh.square() * (a2 - 1) + 1).square()).clamp_min(1e-6)
        G = nv / (nv * (1 - k) + k) * nl / (nl * (1 - k) + k)
        fr = f0 + (1 - f0) * (1 - dot(h, v)).clamp(0, 1).pow(5)
        spec = D * G * fr / (4 * nv * nl).clamp_min(1e-4)
        col = col + ((1 - fr) * (1 - metal) * albedo / torch.pi + spec) * energy * nl * (0.65 + 0.35 * occ)
    return torch.log1p(col), N


def pose_attr(sc, t):
    return np.vstack(
        [np.c_[p["pos"], p["normals"], p["tangents"], p["uv0"]] for p in GS.evaluate_posed_primitives(sc, t)]
    ).astype("f4")


def edge(mask):
    return mask & ~binary_erosion(mask, border_value=1)


class View:
    """All pixel IDs and silhouette matches are selected without gradient."""

    def __init__(self, gt, states, raster, truth, surfaces, rng, camera=None, zoom=False):
        side = self.side = raster.side
        self.dev = raster.device
        self.dims = torch.tensor(truth.dims, device=self.dev)
        self.surfaces = surfaces
        self.truth = truth
        d = gt[:, :3]
        lo, hi = np.percentile(d, [1, 99], axis=0)
        centre = 0.5 * (lo + hi)
        length = float(np.linalg.norm(hi - lo))
        if camera is None:
            a = rng.uniform(-np.pi, np.pi)
            axis = np.array([np.sin(a), rng.uniform(-0.25, 0.4), np.cos(a)])
            eye = (centre + axis * length * rng.uniform(0.88, 1.48)).astype("f4")
            vp = PR._perspective(39.0, 1.0, 0.005 * length, 25 * length) @ PR._look_at(
                eye, centre.astype("f4"), np.array([0, 1, 0], "f4")
            )
            if zoom:
                initial = raster.render(d, surfaces[0], vp)
                ys, xs = np.where(initial >= 0)
                if len(xs):
                    i = rng.integers(len(xs))
                    s = 2160 / side
                    q = np.eye(4, dtype="f4")
                    q[0, 0] = q[1, 1] = s
                    q[:2, 3] = -s * (2 * (np.array([xs[i], ys[i]]) + 0.5) / side - 1)
                    vp = q @ vp
            camera = eye, vp
        self.camera = camera
        eye, vp = camera
        self.eye = torch.as_tensor(eye, device=self.dev)
        self.vp = torch.as_tensor(vp, device=self.dev)
        masks = [raster.render(x, s, vp) for x, s in zip([d] + states, surfaces)]
        good = np.logical_and.reduce([a >= 0 for a in masks])
        self.gt = torch.as_tensor(gt, device=self.dev)
        self.masks = [torch.as_tensor(x.ravel(), device=self.dev, dtype=torch.long) for x in masks]
        self.good = np.flatnonzero(good)
        self.boundary = []
        dest = edge(masks[0] >= 0)
        if not len(self.good):
            return
        near = (
            distance_transform_edt(~dest, return_distances=False, return_indices=True) if dest.any() else None
        )
        for i, m in enumerate(masks[1:]):
            y, x = np.where(edge(m >= 0))
            if not len(x) or near is None:
                self.boundary.append(None)
                continue
            j = rng.choice(len(x), min(len(x), 1024), replace=False)
            y, x = y[j], x[j]
            ids = torch.tensor(m[y, x].astype("i8"), device=self.dev)
            pix = self.vp.new_tensor(np.c_[x, y] + 0.5)
            target = self.vp.new_tensor(near[:, y, x].T[:, ::-1].copy() + 0.5)
            f = surfaces[i + 1].f[ids]
            tri = self.vp.new_tensor(states[i])[f]
            bar = project(tri, pix, self.vp, side)[:, 0].clamp(0, 1)
            self.boundary.append((f, bar / bar.sum(-1, keepdim=True).clamp_min(1e-6), target))

    def contour(self, x, j):
        z = self.boundary[j - 1]
        if z is None:
            return x.new_zeros(())
        f, b, target = z
        v = clip((x[f, :3] * b[:, :, None]).sum(1), self.vp)
        q = 0.5 * self.side * (1 + v[:, :2] / safe(v[:, 3:]))
        return ((q - target).square().sum(1) + 0.01).sqrt().clamp_max(32).mean() / 16

    def at(self, attrs, ids, j):
        xy = torch.stack([ids % self.side, ids // self.side], 1).float() + 0.5
        return pixels(attrs, self.surfaces[j], self.masks[j][ids], xy, self.vp, self.side, self.dims)


class Batch:
    def __init__(self, cage, src, truth, mapping, raster, poses, temporal):
        self.cage = cage
        self.src = src
        self.raster = raster
        self.poses = poses
        self.temporal = temporal
        dev = cage.x.device
        self.truth = truth
        self.rigs = [Rig(s, dev) for s in (cage.base, cage.template)]
        self.surfaces = [Surface(s, mapping, dev) for s in (src, cage.base, cage.template)]
        self.surfaces.append(self.surfaces[-1])
        self.surfaces = self.surfaces if temporal else self.surfaces[:3]
        # Map the render-order parent attributes to their child occurrences.
        ids = []
        offset = 0
        for i in G.array_offsets(cage.base):
            p = M.parts(cage.base)[i]
            f = p.faces
            e = np.unique(np.sort(np.stack((f, np.roll(f, -1, 1)), 2).reshape(-1, 2), axis=1), axis=0)
            q = np.arange(len(p.pos))
            ids.append(np.vstack((np.c_[q, q], e)) + offset)
            offset += len(q)
        self.lift = torch.tensor(np.vstack(ids), device=dev, dtype=torch.long)
        self.faces = [self.indices(r) for r in self.rigs]
        self.ref = {}
        self.count = 0

    @staticmethod
    def indices(rig):
        ps = M.parts(rig.sc)
        off = 0
        f = []
        for i in G.array_offsets(rig.sc):
            p = ps[i]
            f.append(p.faces.astype("i8") + off)
            off += len(p.pos)
        return torch.tensor(np.vstack(f), device=rig.dev)

    def endpoints(self, x, y, t):
        a, b = [r.pose(v, t) for r, v in zip(self.rigs, [x, y])]
        return [a, b] + ([torch.lerp(a[self.lift].mean(1), b, 0.5)] if self.temporal else [])

    @torch.no_grad()
    def refresh(self, x, y, seed):
        rng = np.random.default_rng(seed)
        for attempt in range(8):
            t = self.poses[int(rng.integers(0, len(self.poses) // 2)) * 2]
            times = [t, self.poses[self.poses.index(t) + 1]] if self.temporal else [t]
            views = []
            for u in times:
                attr = self.endpoints(x, y, u)
                if u not in self.ref:
                    self.ref[u] = [area(z[:, :3], f) for z, f in zip(self.initial(u), self.faces)]
                v = View(
                    pose_attr(self.src, u),
                    [p[:, :3].contiguous().cpu().numpy() for p in attr],
                    self.raster,
                    self.truth,
                    self.surfaces,
                    rng,
                    views[0].camera if views else None,
                    zoom=attempt < 3 and seed % 5 != 0,
                )
                views.append(v)
                if len(v.good) < 128:
                    break
            if len(views) != len(times) or any(len(v.good) < 128 for v in views):
                continue
            ids = views[0].good if len(views) == 1 else np.intersect1d(views[0].good, views[1].good)
            if len(ids) < 128:
                continue
            self.views = views
            self.times = times
            self.ids = torch.tensor(ids, device=x.device)
            self.count += 1
            return
        raise ValueError("no training visibility after 8 fixed attempts")

    @torch.no_grad()
    def initial(self, t):
        return [
            self.rigs[0].pose(self.cage.x[self.cage.old], t),
            self.rigs[1].pose(
                self.cage.x.new_tensor(np.vstack([op.points(op.V)[op.reindex] for op in self.cage.ops])), t
            ),
        ]

    def build(self, x, y, n, gen, stop):
        ids = self.ids[torch.randint(len(self.ids), (n,), generator=gen, device=x.device)]
        queries = []
        observations = []
        guards = []
        edges = []
        for t, v in zip(self.times, self.views):
            poses = self.endpoints(x, y, t)
            for z, f, base in zip(poses, self.faces, self.ref[t]):
                ratio = dot(area(z[:, :3], f), base) / dot(base, base).clamp_min(1e-28)
                guards.append((0.25 - ratio).relu().clamp_max(5).square().mean())
            light = [
                torch.randn(3, device=x.device, generator=gen),
                1 + torch.rand(3, device=x.device, generator=gen) * 2,
                torch.randn(3, device=x.device, generator=gen),
                torch.ones(3, device=x.device),
                0.18,
            ]
            if len(observations):
                light = observations[0][-1]
            p, g, l, f, ok = v.at(v.gt, ids, 0)
            gt = self.truth.sample(g, p[:, 10:], l)
            target, N = shade(p, gt, f, v.eye, light)
            records = []
            for j, (z, level) in enumerate(zip(poses, (0.0, 1.0, 0.5)), 1):
                if stop:
                    z = z.detach()
                q, group, lod, factor, visible = v.at(z, ids, j)
                queries.append((group, q[:, 10:], lod, lod.new_full(lod.shape, level)))
                records.append((q, factor, visible & ok, lod, v.eye))
                edges.append(v.contour(z, j))
            observations.append((records, target, N, gt, light))
        return queries, observations, torch.stack(guards).mean(), torch.stack(edges).mean()


def losses(pred, obs):
    photo = []
    tails = []
    aux = []
    err = []
    valid = []
    it = iter(pred)
    for states, target, ns, truth, light in obs:
        e = []
        m = []
        for p, f, ok, lod, eye in states:
            y = next(it)
            color, N = shade(p, y, f, eye, light)
            d = color - target
            e.append(d)
            m.append(ok)
            r = ((d.square() + 1e-6).sqrt() - 0.001).mean(-1)
            photo.append((r * ok).sum() / ok.sum().clamp_min(1))
            tails.append((r * ok).topk(max(1, len(r) // 10)).values.mean())
            al = (y[:, :3] - truth[:, :3]).abs().mean(1)
            nr = (1 - dot(N, ns).squeeze(-1)).clamp_min(0) * torch.exp(-lod)
            aux.append(((al + 0.2 * nr) * ok).sum() / ok.sum().clamp_min(1))
        err.append(e)
        valid.append(m)
    tm = target.new_zeros(())
    if len(err) > 1:
        # Same screen positions and same light in both frames. Preserve reference changes.
        for j, k in [(0, 2), (2, 1), (1, 0)]:
            ok = valid[0][j] & valid[1][k]
            tm = tm + ((err[1][k] - err[0][j]).abs().mean(1) * ok).sum() / ok.sum().clamp_min(1) / 3
        tm = tm + 0.25 * ((err[0][1] - err[0][0]).abs().mean(1) * (valid[0][0] & valid[0][1])).mean()
    return tuple(torch.stack(z).mean() for z in (photo, tails, aux)) + (
        tm,
        torch.stack([i.float().mean() for l in valid for i in l]).mean(),
    )
