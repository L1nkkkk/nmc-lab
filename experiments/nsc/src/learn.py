"""Per-asset encoders. No torch import in the public decoder."""

from format10 import *
import torch as t
from torch import nn
from sklearn.cluster import MiniBatchKMeans

t.set_num_threads(1)
trace = []


def net(ni, no, w=16):
    return nn.Sequential(nn.Linear(ni, w), nn.ReLU(), nn.Linear(w, no))


def weights(h, k="h"):
    return {
        k + str(i): x.detach().numpy().astype("f2")
        for i, x in enumerate([h[0].weight.T, h[0].bias, h[2].weight.T, h[2].bias])
    }


def qt(z):
    a = z.clamp(-1.96, 1.96)
    return a + ((a * 64).round() / 64 - a).detach()


def qt8(z):
    return np.rint(z.detach().numpy().clip(-1.96, 1.96) * 64).astype("i1")


def tt(x):
    return t.from_numpy(np.ascontiguousarray(x, "f"))


def latent(z):
    return nn.Parameter(tt(z))


def stats(y):
    return np.stack(
        [
            y.mean(0),
            np.maximum(
                y.std(0), np.r_[np.full(y.shape[1] - 8, 1e-7), np.full(8, 0.025)]
            ),
        ]
    ).astype("f")


def standard(y, s):
    return (y - s[0]) / s[1]


def fit(models, par, loss, steps=140):
    learn = [{"params": m.parameters(), "lr": 0.018} for m in models]
    for x in par:
        learn.append({"params": [x], "lr": 0.055})
    opt = t.optim.Adam(learn, foreach=False)
    for i in range(steps):
        if i in [steps * 3 // 4, steps * 9 // 10]:
            for g in opt.param_groups:
                g["lr"] *= 0.34
        opt.zero_grad(set_to_none=True)
        res = loss(i)
        res.backward()
        opt.step()
        if i in [0, steps // 2, steps - 1]:
            trace.append((i, float(res.detach())))


def err(r, a):
    return 1.5 * r[:, :a].square().mean() + r[:, a:].square().mean()


def A(y, a, k, mode, steps):
    # Same private capacity and serialized head shapes. Mask inactive weights on export.
    g, m = net(k, a, 12), net(k, 8, 16)
    ng = 1 if a == 1 else min(3, k // 2)
    z = latent(np.random.randn(len(y), k) * 0.06)
    mask = t.arange(k) < ng
    yy = tt(y)

    def loss(i):
        x = qt(z)
        geo = g(x * mask)
        if mode == "AS":
            mx = x * (~mask)
        elif mode == "AF":
            mx = t.where(mask, x.detach(), x)
        else:
            mx = x
        return err(t.cat([geo, m(mx)], 1) - yy, a)

    fit([g, m], [z], loss, steps)
    with t.no_grad():
        g[0].weight[:, ~mask] = 0
        if mode == "AS":
            m[0].weight[:, mask] = 0
    return dict(latent=qt8(z), **weights(g, "g"), **weights(m, "m"))


def B(y, a, v, size, steps):
    box = np.stack([v[:, :3].min(0), np.maximum(np.ptp(v[:, :3], axis=0), 1e-9)])
    uv = tt(tri(v, box)[:, :, ::-1].copy() * 2 - 1)
    z = latent(np.random.randn(3, size, size, 4) * 0.08)
    h = net(12, y.shape[1], 24)
    yy = tt(y)

    def loss(i):
        out = nn.functional.grid_sample(
            qt(z).permute(0, 3, 1, 2),
            uv[:, None],
            align_corners=True,
            padding_mode="border",
        )
        return err(h(out[:, :, 0].reshape(12, -1).T) - yy, a)

    fit([h], [z], loss, steps)
    return dict(extent=box, planes=qt8(z), **weights(h))


def C(y, a, v, p, size, steps):
    z = latent(np.random.randn(*((size, size, 6) if p else (len(v), 3))) * 0.07)
    h = net(10 if p else 6, y.shape[1], 24)
    yy = tt(y)
    if p:
        uv = tt(lattice(64)[:, ::-1].copy() * 2 - 1)
        freq = tt(patchx(v, p, z.detach().numpy())[:, 6:])

    def loss(i):
        if p:
            f = nn.functional.grid_sample(
                qt(z).permute(2, 0, 1)[None], uv[None, None], align_corners=True
            )[0, :, 0].T
            x = t.cat([f, freq], 1)
        else:
            x = t.cat([qt(z), tt(v[:, :3])], 1)
        return err(h(x) - yy, a)

    fit([h], [z], loss, steps)
    return dict(ctrl=qt8(z), **weights(h))


def D(y, a, v, d, p, parts, mode, rate, steps):
    ids = groups(d, p)
    nb = []
    data = []
    for i in [1, 2]:
        parent = neigh(np.concatenate(ids[:i]), ids[i], v, p)
        nb.append(parent)
        avg, x = context(y, parent)
        data.append((x, y[ids[i]] - avg))
    if mode in ["D", "DS"]:
        h = net(y.shape[1] * 2, y.shape[1], 16)
        x, q = [tt(np.vstack(z)) for z in zip(*data)]
        if mode == "DS":
            # Split hidden units between private decoders, keep identical physical tensor shapes.
            cols = (t.arange(y.shape[1] * 2) % y.shape[1]) < a
            row = t.arange(16) < 6
            gates = [
                (h[0].weight, row[:, None] == cols[None]),
                (h[2].weight, cols[: y.shape[1], None] == row[None]),
            ]
            for par, mask in gates:
                par.data *= mask
                par.register_hook(lambda grad, mask=mask: grad * mask)
        fit([h], [], lambda i: err(h(x) - q, a), min(steps, 115))
        parts[0].update(weights(h))
    ks = [[5, 3], [7, 4], [9, 6]][rate]
    parts[0]["depth"] = np.array(ks, "u1")
    vals = np.zeros_like(y)
    for i, idx in enumerate(ids):
        pred = predD(
            vals,
            np.concatenate(ids[:i]) if i else [],
            idx,
            v,
            p,
            parts[0],
            mode[0] == "D",
        )
        delta = y[idx] - pred
        sf = []
        for k, key, sl in zip(ks, ["geom", "mat"], [slice(None, a), slice(a, None)]):
            top = 2 ** (k - 1) - 1
            r = delta[:, sl]
            step = np.maximum(np.abs(r).max(0), 1e-7) / top
            q = np.rint(r / step).clip(-top, top)
            vals[idx, sl] = pred[:, sl] + q * step
            parts[i][key] = bits((q + top).astype("u2"), k)
            sf.extend(step)
        parts[i]["sf"] = np.array(sf, "f")
    return {}


def fitbooks(y, layers, seed):
    x = y.copy()
    out = []
    for j in range(layers):
        alg = MiniBatchKMeans(
            n_clusters=16, n_init=2, random_state=seed + j, max_iter=60, batch_size=768
        )
        alg.fit(x)
        q = alg.cluster_centers_.astype("f2").astype("f")
        x -= q[((x[:, None] - q) ** 2).sum(2).argmin(1)]
        out.append(q)
    return np.stack(out).astype("f2")


def indexbook(x, b):
    r = x.copy()
    idx = []
    for c0 in b.astype("f"):
        j = ((r[:, None] - c0) ** 2).sum(2).argmin(1)
        r -= c0[j]
        idx.append(j)
    return bits(np.stack(idx, 1), 4), x - r


def F(y, a, k, tag, steps, seed, prior=None):
    sep = tag == "FS"
    # Every stage uses one nibble. Joint and split share total index rate.
    g = max(1, round(k * (0.28 if a == 1 else 0.42)))
    dims = [(y[:, :a], g, "g"), (y[:, a:], k - g, "m")] if sep else [(y, k, "h")]
    d = dict(stages=np.array([b for _, b, _ in dims], "u1"))
    for i, (target, b, code) in enumerate(dims):
        key = "book" + str(i)
        book = fitbooks(target, b, seed) if prior is None else prior[key]
        ix, z = indexbook(target, book)
        d[key] = book
        d["idx" + str(i)] = ix
        if prior is None:
            dim = target.shape[1]
            h = net(dim, dim, 10)
            x = tt(z)
            dy = tt(target - z)
            fit([h], [], lambda i: (h(x) - dy).square().mean(), min(steps, 85))
            d.update(weights(h, code))
        else:
            d.update({code + str(j): prior[code + str(j)] for j in range(4)})
    return d


def explicitenc(v, d, b, lift):
    q, s = quant(v[:, 2], b)
    d[0].update(dict(depth=np.array([b], "u1"), scale=s))
    if lift:
        d[0]["lift"] = bytes([1])
    for i, idx in enumerate(chunks(64)):
        x = q[idx].astype("i")
        if lift and i:
            x = (x - np.rint(bilinear_parent(q, i))) % (2**b)
        d[i]["geom"] = bits(x, b)


def I(m, steps, k):
    # Port of NSC09 net.train, I path only
    n = len(m) // 4
    x = (
        m.reshape(n, 4, n, 4, 8).transpose(0, 2, 1, 3, 4).reshape(-1, 128).astype("f")
        / 255
    )
    mu = x.mean(0)
    std = x.std(0).clip(0.045)
    d = tt((x - mu) / std)
    _, _, V = t.pca_lowrank(d, q=k, niter=3, center=False)
    a = d @ V
    z = nn.Parameter((a / a.std(0).clamp(min=0.001) * 0.34).clamp(-0.94, 0.94))
    h = net(k + 4, 128, 24)

    def loss(i):
        x = z.clamp(-1, 1)
        x = x + ((x * 127).round() / 127 - x).detach()
        return ((h(t.cat([x, x[:, :4].square()], 1)) - d).square() * tt(std)).mean()

    fit([h], [z], loss, steps)
    with t.no_grad():
        h[2].weight *= tt(std[:, None])
        h[2].bias *= tt(std)
        h[2].bias += tt(mu)
    return dict(
        latent=np.rint(z.detach().numpy().clip(-1, 1) * 127).astype("i1"), **weights(h)
    )


def compress(
    data, p, tag, rate=1, seed=17, steps=175, foot=None, protect=False, prior=None
):
    t.manual_seed(seed)
    np.random.seed(seed)
    trace.clear()
    v, gs, m, em = data
    a = 1 if p else 3
    if tag in ["E", "EQ"]:
        from cluster import build

        return build(data, p, tag, steps)
    b = [10, 12, 16][rate] if tag in ["T", "Q", "I"] else 9
    parts = base(v, gs, p, b, tag)
    if tag == "Q" and not p:
        for part in parts:
            nv, nf = map(int, part["nm"])
            part["vb"] = dec(part["vb"], True, nv).tobytes()
            part["ib"] = dec(part["ib"], False, nf).astype("u2").tobytes()
        parts[0]["plain"] = bytes([1])
    if em is not None:
        parts[0]["glow"] = astc(rgbaxyz(em), 6)
    if tag in ["T", "Q", "I"]:
        if p:
            explicitenc(v, parts, [8, 10, 12][rate], tag != "Q")
        if tag == "I":
            parts[0].update(I(m, min(380, steps * 2), [4, 8, 12][rate]))
        else:
            parts[0]["astc"] = fittex(m, *(foot or [(10, 10), (6, 6), (4, 4)][rate]))
        return stream(parts, tag, p)
    d = merged(parts)
    vb, fs = anchor(d, p)
    mc = (
        sample(m.astype("f") / 255, vb[:, 10:12])
        if not p
        else m.reshape(-1, 8).astype("f") / 255
    )
    tar = np.c_[v[:, 3 - a : 3] - vb[:, 3 - a : 3], mc]
    s = stats(tar)
    y = standard(tar, s)
    parts[0]["scale"] = s
    if tag[0] == "A":
        obj = A(y, a, [3, 4, 7][rate] if p else [4, 6, 9][rate], tag, steps)
    if tag == "B":
        obj = B(y, a, vb, [23, 35, 47][rate], steps)
    if tag == "C":
        obj = C(y, a, vb, p, [17, 33, 49][rate], steps)
    if tag in ["D", "DS", "L"]:
        obj = D(y, a, vb, d, p, parts, tag, rate, steps)
    if tag[0] == "F":
        obj = F(y, a, [4, 8, 12][rate], tag, steps, seed, prior)
    if tag == "U":
        k = [2, 4, 6][rate]
        q, r = quant(tar, k)
        obj = dict(depth=bytes([k]), scalar=bits(q, k), scale=r)
    parts[0].update(obj)
    raw = stream(parts, tag, p)
    if protect:
        pred = infer(tag, parse(raw)[2], vb, p)
        val = tar[:, :a] - pred[:, :a]
        epsilon = (
            np.linalg.norm(np.ptp(v[:, :3], axis=0)) * [0.00015, 0.00006, 0.00001][rate]
        )
        r = np.rint(val / epsilon)
        k = int(np.ceil(np.log2(abs(r).max() + 1))) + 1
        parts[2].update(
            dict(
                kf=bytes([k]),
                unit=np.array([epsilon], "f"),
                fix=bits(r + 2 ** (k - 1) - 1, k),
            )
        )
        if not p:
            out = decode(stream(parts, tag, p))[2]
            parts[2]["tail"] = fittex(
                u8(0.5 + (m.astype("f") - out) / 510.0),
                *[(10, 10), (6, 6), (4, 4)][rate],
            )
        raw = stream(parts, tag, p)
    return raw


def write(n, tag, rate=1, seed=17, **kw):
    start = time.perf_counter()
    suffix = ("X" if kw.get("protect") else "") + (
        "W" if kw.get("prior") is not None else ""
    )
    if kw.get("foot"):
        suffix += "x" + "x".join(map(str, kw["foot"]))
    label = f"{n}-{tag}{suffix}-{rate}-{seed}"
    b = compress(getdata(n), sheet(n), tag, rate, seed, **kw)
    Path("streams/" + label + ".s10").write_bytes(b)
    import json

    z = gzip.compress(b, 6, mtime=0)
    assert gzip.decompress(z) == b
    print(
        label,
        len(b),
        len(z),
        round(time.perf_counter() - start, 3),
        json.dumps(trace),
        flush=True,
    )
    return b


getdata = lru_cache(None)(dataset)
if __name__ == "__main__":
    for n in ["plate", "rock"]:
        for tag in ["T", "Q", "I", "A", "AS", "AF", "B", "C", "D", "L", "F", "FS", "U"]:
            write(n, tag)
