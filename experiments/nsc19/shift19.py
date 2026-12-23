"""NSC port of ntc_learning EXP-026 shift_xr2. See README for deliberate differences."""

from protocol19 import need
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import geo18 as G  # noqa: F401
import tex_codecs as T

PAIR = ((0, 1), (0, 1), (2, 1), (2, 3), (4, 3), (4, 5))
stack = torch.stack


def slots(src):
    keys = []
    mapping = []
    for m in src.materials:
        key = (m.base_img, m.normal_img, m.mr_img, m.occ_img)
        if m.alpha_mode != "OPAQUE" or None in key[:3] or m.occ_img not in (None, m.mr_img):
            mapping.append(-1)
            continue
        if key not in keys:
            keys.append(key)
        mapping.append(keys.index(key))
    need(keys and min(mapping) >= -1, "no eligible PBR")
    return keys, mapping


def inputs(src, keys, rebake=None):
    # Do not apply metallic factors twice. Store the raw ORM channels.
    for ib, inorm, io, ia in keys:
        base = src.decode_image_rgba(ib)
        h, w = base.shape[:2]
        x = np.empty((h, w, 8), "u1")
        x[:, :, :3] = base[:, :, :3]
        for image, index, sl in [(io, slice(0, 3), [3, 6, 7]), (inorm, slice(0, 2), [4, 5])]:
            a = src.decode_image_rgba(image)[:, :, index]
            if image == inorm and rebake:
                a = np.load(rebake / f"{image}.npy", allow_pickle=False)
            if a.shape[:2] != (h, w):
                from PIL import Image

                a = np.stack(
                    [
                        np.asarray(Image.fromarray(b).resize((w, h), Image.Resampling.BILINEAR))
                        for b in a.transpose(2, 0, 1)
                    ],
                    -1,
                )
            x[:, :, sl] = a
        if ia is None:
            x[:, :, 3] = 255
        src._img_cache.clear()
        yield x


def layout(dims, device):
    sizes = torch.tensor(
        [[(max(1, w >> j), max(1, h >> j)) for j in range(6)] for w, h in dims], device=device
    )
    n = sizes.prod(-1).flatten()
    offsets = (n.cumsum(0) - n).view(len(dims), 6, 1)
    return torch.cat((sizes, offsets), -1)


def taps(tab, g, l, uv):
    w, h, off = tab[g, l].unbind(-1)
    xy = uv * stack([w, h], -1) - 0.5
    xy0 = xy.floor()
    a, b = (xy - xy0).unbind(-1)
    x, y = xy0.long().unbind(-1)
    x0, x1 = x % w, (x + 1) % w
    r0, r1 = off + (y % h) * w, off + ((y + 1) % h) * w
    return stack([r0 + x0, r0 + x1, r1 + x0, r1 + x1], -1), stack(
        [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], -1
    )


def interp(buf, addr, w):
    x = buf.index_select(0, addr.flatten()).reshape(*addr.shape, buf.size(-1))
    return (x * w[..., None]).sum(-2)


def levels(lod):
    l = lod.clamp(0, 5)
    i = l.long()
    return stack([i, (i + 1).clamp_max(5)], 1), (l - i)[:, None]


def reduce_img(x, h, w):
    return F.interpolate(x.permute(2, 0, 1).unsqueeze(0).float(), (h, w), mode="area")[0].permute(1, 2, 0)


class Truth:
    def __init__(self, images, device):
        chunks = []
        self.dims = []
        for im in images:
            h, w = im.shape[:2]
            self.dims.append((w, h))
            x = torch.as_tensor(im, device=device)
            for j in range(6):
                if j:
                    x = reduce_img(x, max(1, h >> j), max(1, w >> j)).round().byte().contiguous()
                chunks.append(x.reshape(-1, 8))
        self.table = layout(self.dims, device)
        self.buf = torch.cat(chunks)

    def sample(self, g, uv, lod):
        l, a = levels(lod)
        y = interp(self.buf, *taps(self.table, g[:, None], l, uv[:, None]))
        return torch.lerp(y[:, 0], y[:, 1], a) / 255


def grid_dims(dims, rate):
    return [
        (
            max(32, round(w * min(1, rate / max(w, h)) / 32) * 32),
            max(32, round(h * min(1, rate / max(w, h)) / 32) * 32),
        )
        for w, h in dims
    ]


def quant(x):
    return (x * 256 + 127.5).clamp(0, 255).round().to(torch.uint8)


def unquant(x):
    return (x.float() - 127.5) / 256.0


def decompose(h, coefs):
    # coefs [6,8,9], columns 0:8 are slopes, 8 is bias.
    for k, j in enumerate([0, 1, 3, 5]):
        avg = coefs[j]
        if j in (1, 3):
            avg = (coefs[j] + coefs[j + 1]) * 0.5
            delta = coefs[j + 1] - coefs[j]
            u, s, v = torch.linalg.svd(delta[:, :8], full_matrices=False)
            h["A"][k - 1].copy_(s[:2, None].sqrt() * v[:2])
            h["B"][k - 1].copy_(u[:, :2] * s[:2].sqrt())
            h["c"][k - 1].copy_(delta[:, 8])
        h["W"][k].copy_(avg[:, :8])
        h["b"][k].copy_(avg[:, 8])


def expand(h):
    weights = []
    for j in range(6):
        k = (j + 1) // 2
        w, b = h["W"][:, k], h["b"][:, k]
        if 0 < j < 5:
            s = 0.5 if j % 2 == 0 else -0.5
            w = w + s * h["B"][:, k - 1] @ h["A"][:, k - 1]
            b = b + s * h["c"][:, k - 1]
        weights.append(torch.cat((w, b[..., None]), -1))
    return stack(weights, 1)


class Shift(nn.Module):
    def __init__(self, dims, conditional, device):
        super().__init__()
        self.dims = dims
        self.tab = layout(dims, device)
        self.pair = torch.tensor(PAIR, device=device)
        n = sum(max(1, w >> j) * max(1, h >> j) for w, h in dims for j in range(6))
        self.grid = nn.Parameter(torch.zeros(n, 4, device=device))
        shapes = dict(W=(4, 8, 8), b=(4, 8), A=(2, 2, 8), B=(2, 8, 2), c=(2, 8))
        if conditional:
            shapes["correction"] = (6, 3, 9)
        self.head = nn.ParameterDict(
            {k: nn.Parameter(torch.zeros(len(dims), *s, device=device)) for k, s in shapes.items()}
        )
        self.conditional = conditional

    def forward(self, g, uv, lod, level):
        l, a = levels(lod)
        ids, w = taps(self.tab, g[:, None, None], self.pair[l], uv[:, None, None, :])
        x = interp(self.grid, ids, w).flatten(2)
        x = torch.cat((x, torch.ones_like(x[:, :, :1])), -1)
        raw = (expand(self.head)[g[:, None], l] * x[:, :, None]).sum(-1)
        if self.conditional:
            res = (self.head["correction"][g[:, None], l] * x[:, :, None]).sum(-1)
            res = res * (level[:, None, None] - 0.5)
            raw = raw + F.pad(res, (4, 1))
        y = torch.lerp(raw[:, 0], raw[:, 1], a)
        return y + (y.clamp(0, 1) - y).detach()

    @torch.no_grad()
    def init(self, t):
        # Bounded PCA initialization on paired residual/coarse grids and sampled ridge fits.
        for i, (w, h) in enumerate(self.dims):
            for j in (0, 2, 4):
                planes = []
                for k in (j, j + 1):
                    u, v, off = t.table[i, k].tolist()
                    img = t.buf[off : off + u * v].view(v, u, 8)
                    planes.append(reduce_img(img, h >> k, w >> k) / 255)
                f, c = planes
                up = F.interpolate(
                    c.permute(2, 0, 1)[None], f.shape[:2], mode="bilinear", align_corners=False
                )[0].permute(1, 2, 0)
                basis = None
                for k, z in ((j, f - up), (j + 1, c)):
                    r = z.reshape(-1, 8)
                    if k != j:
                        r = r - (r @ basis) @ basis.T
                    r = r - r.mean(0)
                    sub = r[:: max(1, len(r) // 32768)].double()
                    basis = torch.linalg.eigh((sub.T @ sub).cpu())[1][:, -4:].float().to(r.device)
                    v = r @ basis
                    v = v * 0.46 / v.abs().amax(0).clamp_min(0.025)
                    off = int(self.tab[i, k, 2])
                    self.grid[off : off + len(r)].copy_(v)
            uv = torch.rand((8192, 2), device=self.grid.device)
            group = torch.full((len(uv),), i, device=uv.device)
            coefs = []
            for j, pair in enumerate(PAIR):
                y = t.sample(group, uv, torch.full_like(group, j, dtype=torch.float))
                x = torch.cat(
                    [interp(self.grid, *taps(self.tab, group, k, uv)) for k in pair]
                    + [torch.ones_like(uv[:, :1])],
                    1,
                )
                w = torch.linalg.solve(x.T @ x + torch.eye(9, device=x.device) * 0.03, x.T @ y)
                coefs.append(w.T)
            decompose({k: x[i] for k, x in self.head.items()}, stack(coefs))

    def pieces(self):
        for i, (w, h) in enumerate(self.dims):
            for j in range(6):
                yield i, j, w >> j, h >> j

    @torch.no_grad()
    def encode(self):
        # Compare two real BC7 encodings per physical block by task-weighted error.
        # Include the conditional normal/roughness response at BOTH endpoint geometries.
        data = {}
        start = 0
        coeff = expand(self.head)
        for i, j, w, h in self.pieces():
            src = self.grid[start : start + w * h].reshape(h, w, 4)
            x = quant(src).cpu().numpy()
            matrices = []
            for k, pair in enumerate(PAIR):
                if j not in pair:
                    continue
                for g in (-0.5, 0.5):
                    m = coeff[i, k].clone()
                    if self.conditional:
                        m[4:7] += g * self.head["correction"][i, k]
                    u = 4 * pair.index(j)
                    matrices.append(m[:, u : u + 4] * m.new_tensor([1, 1, 1, 0.65, 2, 2, 1, 0.8])[:, None])
            mat = torch.cat(matrices)
            gram = mat.T @ mat
            chosen = score = None
            for profile in ("fast", "rotate"):
                code = T.encode_bc7(x, profile)
                arr = np.frombuffer(code, dtype="u1").reshape(-1, 16)
                y = unquant(torch.as_tensor(T.decode_bc7(code, w, h), device=src.device))
                err = src - y
                mse = ((err @ gram) * err).sum(-1)
                block = F.avg_pool2d(mse[None, None], 4, 4, ceil_mode=True).flatten().cpu().numpy()
                if chosen is None:
                    chosen, score = arr.copy(), block
                else:
                    use = block < score
                    chosen[use] = arr[use]
            data[f"g{i}_{j}"] = chosen
            start += w * h
        self.load_blocks(data)
        return data

    @torch.no_grad()
    def load_blocks(self, data):
        start = 0
        for i, j, w, h in self.pieces():
            buf = data[f"g{i}_{j}"].tobytes()
            im = torch.as_tensor(T.decode_bc7(buf, w, h), device=self.grid.device)
            self.grid[start : start + w * h].copy_(unquant(im.reshape(-1, 4)))
            start += w * h
        need(start == len(self.grid), "BC7 chain size")
        self.grid.requires_grad_(False)

    def export(self, blocks):
        return dict(blocks, **{k: v.detach().cpu().numpy().astype("<f2") for k, v in self.head.items()})

    @classmethod
    def restore(cls, dims, q, device="cpu"):
        net = cls(dims, "correction" in q, device)
        net.load_blocks(q)
        net.head.load_state_dict({k: torch.from_numpy(q[k].astype("f4")) for k in net.head})
        return net
