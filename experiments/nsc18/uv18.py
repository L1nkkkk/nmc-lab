"""CUDA colour registration of interior UV coordinates with a fixed decoded mesh."""

from common18 import *
import igl
import torch.nn.functional as F


def det(uv, f):
    a, b, c = uv[f].astype("f8").transpose(1, 0, 2)
    b -= a
    c -= a
    return b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]


def uv_fit(src, high, base, rec, ids, steps, device):
    curves = []
    ps = []
    # Child centroid barycentrics in its parent's coordinate system.
    B = np.array([[4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, 2]], "f4") / 6
    for i, (h, b, p, ix) in enumerate(zip(M.parts(high), M.parts(base), M.parts(rec), ids)):
        m = src.materials[b.material_id]
        if m.base_img is None:
            ps.append(b)
            continue
        tex = src.decode_image_rgba(m.base_img)
        H, W = tex.shape[:2]
        src._img_cache.clear()
        v = p.pos[p.faces].mean(1).astype("f8")
        _, fi, hit = igl.point_mesh_squared_distance(v, h.pos.astype("f8"), h.faces.astype("i8"))
        x, y, z = h.pos[h.faces[fi]].astype("f8").transpose(1, 0, 2)
        a = y - x
        c = z - x
        q = hit - x
        dot = lambda a, b: np.einsum("ij,ij->i", a, b)
        aa, cc, ac = dot(a, a), dot(c, c), dot(a, c)
        den = aa * cc - ac**2
        u = (cc * dot(q, a) - ac * dot(q, c)) / np.maximum(den, 1e-25)
        w = (aa * dot(q, c) - ac * dot(q, a)) / np.maximum(den, 1e-25)
        uv = np.einsum("ij,ijk->ik", np.c_[1 - u - w, u, w], h.uv0[h.faces[fi]])
        lab = S.components(h)
        src_chart = lab[h.faces[fi, 0]]
        corners = lab[ix[b.faces]]
        good = (
            (corners.repeat(4, axis=0) == src_chart[:, None]).all(1)
            & (den > 1e-25)
            & (np.abs((uv - p.uv0[p.faces].mean(1)) * [W, H]).max(1) < 24)
        )
        raw = np.stack((b.faces, np.roll(b.faces, -1, axis=1)), axis=-1).reshape(-1, 2)
        edges, cnt = np.unique(np.sort(raw, axis=1), axis=0, return_counts=True)
        free = np.ones((len(b.pos), 1), "f4")
        free[edges[cnt != 2].ravel()] = 0
        # Fix extrema to avoid a change in the Q16 texture box.
        free[((b.uv0 == b.uv0.min(0)) | (b.uv0 == b.uv0.max(0))).any(1)] = 0
        row = dict(part=i, valid=int(good.sum()), total=len(good), free=int(free.sum()))
        if good.sum() < 8 or not free.any():
            curves.append(dict(**row, step=0, loss=0.0, max_delta=0.0, reverted=0, grad=0.0))
            ps.append(b)
            continue

        def ten(v, kind=torch.float32):
            return torch.as_tensor(v, dtype=kind, device=device)

        rgb = ten(tex[:, :, :3].copy()).permute(2, 0, 1)[None] / 255
        rgb = F.pad(rgb, (1, 1, 1, 1), mode="circular")
        size = ten([W, H])
        pad = size + 2

        def sample(coords):
            grid = 2 * ((torch.remainder(coords, 1) * size + 1) / pad) - 1
            return F.grid_sample(rgb, grid[None, None], align_corners=False)[0, :, 0].T

        goal = sample(ten(uv[good]))
        k = np.flatnonzero(good)
        tri = ten(b.faces[k // 4].astype("i8"), torch.long)
        weights = ten(B[k % 4])[:, :, None]
        zero = ten(b.uv0)
        mask = ten(free)
        var = torch.zeros_like(zero, requires_grad=True)
        opt = torch.optim.Adam([var], lr=0.10)
        span = torch.clamp_min(zero.amax(0) - zero.amin(0), 1e-12)
        lo = zero.amin(0)
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            delta = 4 * torch.tanh(var) * mask
            cur = zero + delta / size
            snapped = lo + torch.round((cur - lo) * 65535 / span) * span / 65535
            cur = cur + (snapped - cur).detach()
            color = sample((cur[tri] * weights).sum(1))
            loss = ((color - goal) ** 2 + 0.00001).sqrt().mean() + 0.0005 * delta.square().mean()
            loss.backward()
            if step == 0 or step == steps - 1 or (step + 1) % 32 == 0:
                curves.append(
                    dict(
                        **row,
                        step=step + 1,
                        loss=float(loss.detach()),
                        max_delta=float(delta.detach().abs().max()),
                        reverted=0,
                        grad=float(var.grad.norm()),
                    )
                )
            opt.step()
        trial = (zero + 4 * var.detach().tanh() * mask / size).cpu().numpy()
        span_np = np.maximum(np.ptp(b.uv0, axis=0), 1e-20)
        old = det(b.uv0, b.faces)
        for _ in range(32):
            quant = b.uv0.min(0) + np.rint((trial - b.uv0.min(0)) * 65535 / span_np) * span_np / 65535
            new = det(quant, b.faces)
            bad = (np.abs(old) > 1e-14) & (new * old < 0.25 * old**2)
            if not bad.any():
                break
            nodes = np.unique(b.faces[bad])
            trial[nodes] = b.uv0[nodes]
            curves[-1]["reverted"] += int(len(nodes))
        else:
            trial = b.uv0.copy()
            curves[-1]["reverted"] = -1
        ps.append(S.replace(b, uv0=trial.astype("f4")))
    require(any(z["step"] and z["grad"] > 0 for z in curves), "no UV gradient")
    return S.regroup(base, ps), curves
