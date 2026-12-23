"""A paid Q16 control mesh, differentiable crease-aware PN edges and a small rest-space MLP."""

from protocol19 import need
import geo18 as G
from geo18 import M, C, A, GS, S
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def norm(x):
    return F.normalize(x, dim=-1, eps=1.0e-12)


def dot(x, y):
    return (x * y).sum(-1, keepdim=True)


def cross(x, y):
    return torch.cross(x, y, dim=-1)


def area(x, f):
    a, b, c = x[f].unbind(1)
    return cross(b - a, c - a)


def accum(x, f, shape):
    return x.new_zeros((shape, x.size(-1))).index_add(0, f.flatten(), x.repeat_interleave(3, dim=0))


def normal(x, f):
    n = accum(area(x, f), f, len(x))
    return norm(torch.where(dot(n, n) > 1e-30, n, n.new_tensor([0, 0, 1])))


def frame(x, f, uv):
    n = normal(x, f)
    a, b, c = x[f].unbind(1)
    u, v, w = uv[f].unbind(1)
    u1, v1 = (v - u).split(1, 1)
    u2, v2 = (w - u).split(1, 1)
    det = u1 * v2 - u2 * v1
    good = det.abs() > 1e-12
    inv = good.float() / torch.where(good, det, 1.0)
    ts = accum(
        torch.cat([((b - a) * v2 - (c - a) * v1) * inv, ((c - a) * u1 - (b - a) * u2) * inv], 1), f, len(x)
    )
    t, s = ts.chunk(2, 1)
    t = t - n * dot(t, n)
    axis = torch.where(n[:, :1].abs() < 0.9, x.new_tensor([1, 0, 0]), x.new_tensor([0, 1, 0]))
    t = norm(torch.where(dot(t, t) > 1e-16, t, cross(n, axis)))
    hand = torch.where(dot(cross(n, t), s) < 0, -1.0, 1.0)
    return n, t, hand


def mlp():
    net = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 3))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def faces(sc):
    ps = M.parts(sc)
    off = np.cumsum([0] + [len(p.pos) for p in ps])
    return np.vstack([p.faces.astype("i8") + o for p, o in zip(ps, off)])


def fresh(meta, raw, mo):
    ps = [M.build(q, q.pos) for q in M.decode_base(raw["base"], mo)]
    scene = C.restore_scene(meta, ps, raw["rig"], raw.get("aux", {}))
    if "oct" in raw:
        scene = A.with_frames(scene, C.freeze(raw["oct"]))
    return scene


def from_arrays(raw):
    net = mlp()
    net.load_state_dict({k: torch.from_numpy(v.astype("f4")) for k, v in raw.items()})
    return net


class Cage(nn.Module):
    def __init__(self, base, flags, desc, device, trainable=True):
        super().__init__()
        self.base = base
        self.ops = ops = G.ops_for(base, "pn", flags)
        self.template = S.regroup(base, [op.child for op in ops])
        self.net = mlp().to(device)
        tensors = {
            k: []
            for k in (
                "x",
                "lo",
                "span",
                "scale",
                "ctr",
                "size",
                "edge",
                "tri",
                "smooth",
                "old",
                "idx",
                "lift",
            )
        }
        new = sum(len(o.V) for o in ops)
        nv = ne = nrender = 0
        for k, (op, p) in enumerate(zip(ops, M.parts(base))):
            v = op.V
            box = desc[f"box{k}"][:, :3]
            size = max(np.linalg.norm(box[1]), 1e-8)
            i, j = op.e.T
            length = np.linalg.norm(v[i] - v[j], axis=-1)
            scale = np.full(len(v), size)
            np.minimum.at(scale, op.e.ravel(), length.repeat(2))
            scale[op.fixed] = 0
            # Repeated wedges share one variable. Closed/open decisions are paid flags.
            re = np.stack((p.faces, np.roll(p.faces, -1, axis=1)), 2).reshape(-1, 2)
            edges = np.unique(np.sort(re, axis=1), axis=0)
            ids = np.arange(len(p.pos))
            d = dict(
                x=v,
                lo=np.broadcast_to(box[0], v.shape),
                span=np.broadcast_to(box[1], v.shape),
                scale=scale[:, None] * 0.12,
                ctr=np.broadcast_to(box[0] + 0.5 * box[1], v.shape),
                size=np.full((len(v), 1), size),
                edge=op.e + nv,
                tri=op.faces + nv,
                smooth=op.smooth[:, None],
                old=op.key + nv,
                idx=np.r_[nv + op.key, new + ne + op.emap],
                lift=np.vstack((np.c_[ids, ids], edges)) + nrender,
            )
            for key, x in d.items():
                tensors[key].append(x)
            nv += len(v)
            ne += len(op.e)
            nrender += len(p.pos)
        for k, v in tensors.items():
            setattr(
                self,
                k,
                torch.tensor(
                    np.concatenate(v),
                    device=device,
                    dtype=torch.long if k in ("edge", "tri", "old", "idx", "lift") else torch.float32,
                ),
            )
        self.delta = nn.Parameter(torch.zeros_like(self.x))
        self.requires_grad_(trainable)

    def forward(self):
        pos = self.x + self.scale * self.delta.tanh()
        unit = ((pos - self.lo) / self.span.clamp_min(1e-20)).clamp(0, 1)
        q = self.lo + ((unit * 65535).round() / 65535) * self.span
        x = pos + (q - pos).detach()
        i, j = self.edge.T
        n = normal(x, self.tri)
        v = x[j] - x[i]
        length = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        a, b = n[i], n[j]
        bend = 0.125 * (dot(v, b) * b - dot(v, a) * a)
        mid = (x[i] + x[j]) * 0.5
        feat = torch.cat(
            [
                (mid - self.ctr[i]) / self.size[i],
                0.5 * (a + b),
                norm(v).abs(),
                bend / length,
                dot(a, b),
                length / self.size[i],
            ],
            1,
        )
        residual = 0.10 * length * torch.tanh(self.net(feat)) * self.smooth
        y = mid + bend * self.smooth + residual
        return x[self.old], torch.cat([x, y])[self.idx], residual

    @torch.no_grad()
    def export(self, base_data, mo):
        data = dict(base_data)
        xyz = self()[0].cpu().numpy()
        for i, p in enumerate(M.parts(self.base)):
            lo, span = data[f"box{i}"]
            _, _, _, nv, nf, skin = map(int, data[f"desc{i}"])
            need(nv == len(p.pos), "changed cage")
            buf = (
                mo.decode_vertices(data[f"v{i}"].tobytes(), nv, (len(lo) + 1 + 8 * skin) * 2)
                .view("<u2")
                .copy()
            )
            buf[:, :3] = np.rint(
                ((xyz[:nv] - lo[:3]) / np.maximum(span[:3], 1e-20)).clip(0, 1) * 65535
            ).astype("<u2")
            data[f"v{i}"] = np.frombuffer(mo.encode_vertices(buf), np.uint8)
            xyz = xyz[nv:]
        return data, {k: v.detach().cpu().numpy().astype("<f2") for k, v in self.net.state_dict().items()}

    def targets(self, hi):
        # The teacher is frozen once. Nearest point is restricted to the paired source component group.
        with torch.no_grad():
            pts = self()[1].cpu().numpy().astype("f8")
        out = []
        for op, p in zip(self.ops, M.parts(hi)):
            n = len(op.reindex)
            out.append(G.Target(p).nearest(pts[:n]))
            pts = pts[n:]
        need(not len(pts), "target count")
        return self.x.new_tensor(np.vstack(out))


def assign(sc, points):
    ps = []
    for p in M.parts(sc):
        ps.append(M.build(p, points[: len(p.pos)].copy()))
        points = points[len(p.pos) :]
    need(not len(points), "decode topology")
    return S.regroup(sc, ps)


@torch.no_grad()
def reconstruct(meta, raw, mo, device="cpu", off=False):
    b = fresh(meta, raw, mo)
    if "flags" not in raw:
        return b, b
    cage = Cage(b, raw["flags"], raw["base"], device, False)
    if "predictor" in raw and not off:
        cage.net = from_arrays(raw["predictor"]).to(device)
    hi = assign(cage.template, cage()[1].cpu().numpy())
    return b, hi


def pose_mats(sc, t, dev):
    world = GS.evaluate_node_world_matrices(sc, t)
    mats = [
        np.stack([world[j] @ s.inverse_bind_matrices[k] for k, j in enumerate(s.joints)]) for s in sc.skins
    ]
    transforms = []
    for inst in sc.instances:
        for p in sc.primitives[inst.mesh_id]:
            if inst.skin_id is not None and p.joints is not None:
                a = mats[inst.skin_id]
                mat = sum(p.weights[:, k, None, None].astype("f8") * a[p.joints[:, k]] for k in range(4))
            else:
                mat = np.broadcast_to(world[inst.node_id], (len(p.pos), 4, 4))
            transforms.append(mat[:, :3])
    return torch.as_tensor(np.concatenate(transforms), device=dev, dtype=torch.float32)


class Rig:
    def __init__(self, sc, dev):
        self.sc = sc
        self.dev = dev
        ps = M.parts(sc)
        off = np.cumsum([0] + [len(p.pos) for p in ps])
        order = G.array_offsets(sc)
        idx = np.concatenate([np.arange(off[i], off[i + 1]) for i in order])
        self.ix = torch.as_tensor(idx, device=dev)
        self.f = torch.as_tensor(faces(sc), device=dev)
        self.uv = torch.as_tensor(np.vstack([p.uv0 for p in ps]), device=dev)
        self.ranges = [len(ps[i].pos) for i in order]
        self.cache = {}

    def pose(self, x, t):
        if t not in self.cache:
            mat = pose_mats(self.sc, t, self.dev)
            self.cache[t] = (mat[:, :, :3], mat[:, :, 3], torch.linalg.inv(mat[:, :, :3]).transpose(-1, -2))
        m, tr, nm = self.cache[t]
        mul = lambda a, v: (a @ v[self.ix, :, None]).squeeze(-1)
        n, tan, hand = frame(x, self.f, self.uv)
        return torch.cat(
            [mul(m, x) + tr, norm(mul(nm, n)), norm(mul(m, tan)), hand[self.ix], self.uv[self.ix]], 1
        )


def morph(low, high, g, carry=False):
    """Blend AFTER posing. The zero endpoint is exactly the planar skinned parent."""
    if g == 0:
        return low
    out = []
    for p, q in zip(low, high):
        f = p["faces"]
        e = np.stack((f, np.roll(f, -1, axis=1)), 2).reshape(-1, 2)
        e = np.unique(np.sort(e, axis=1), axis=0)
        fields = {}
        for key in ("pos", "normals", "tangents"):
            a = p[key]
            src = np.vstack([a, a[e].mean(1)])
            z = 0.0 if carry and key != "pos" else g
            fields[key] = src * (1 - z) + q[key] * z
        out.append(dict(q, **fields))
    return out
