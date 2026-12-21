"""meshoptimizer clusters, local coordinates, neural shared decoder, explicit halo."""

from format10 import *


def split(v, f):
    num = fn("buildMeshletsBound", U, U, U, U)(f.size, 64, 96)
    arr = np.empty((num, 4), "u4")
    ind = np.empty(num * 64, "u4")
    tri = np.empty(num * 96, "u1").reshape(-1, 3)
    num = fn("buildMeshlets", U, P, P, P, P, U, P, U, U, U, U, F)(
        ptr(arr),
        ptr(ind),
        ptr(tri),
        ptr(f),
        f.size,
        ptr(v),
        len(v),
        v.strides[0],
        64,
        96,
        0.0,
    )
    return [
        (ind[i : i + a], tri.ravel()[j : j + 3 * b].reshape(-1, 3))
        for i, j, a, b in arr[:num]
    ]


def features(pos):
    # per meshlet, independent of any camera or high precision vertex stream
    x = 2 * pos.astype("f") / 255 - 1
    return np.c_[x, np.sin(3 * x), np.cos(3 * x), x * np.roll(x, 1, 1)]


def build(data, p, tag, steps):
    from learn import fit, weights, tt, err, qt, qt8, latent, net, stats, standard, t

    v, gs, m, em = data
    lst = split(v, gs[-1])
    ids = np.concatenate([r[0] for r in lst])
    _, back, cnt = np.unique(
        v[ids, :3], axis=0, return_inverse=True, return_counts=True
    )
    multi = cnt[back.ravel()] > 1
    frames, sc = quant(v[:, 3:12], 16)
    a = 1 if p else 3
    color = sample(m.astype("f") / 255, v[:, 10:12])
    d = dict(size=np.array([len(v)], "u4"), basis=sc)
    codes = []
    xx = []
    res = []
    owner = []
    offset = 0
    for j, (idx, f) in enumerate(lst):
        mask = multi[offset : offset + len(idx)]
        offset += len(idx)
        q, r = quant(v[idx, :3], 8)
        b = dq(q, r)
        xx.append(features(q))
        res.append(np.c_[v[idx, 3 - a : 3] - b[:, 3 - a : 3], color[idx]])
        owner.extend([j] * len(idx))
        page = dict(
            ids=idx.astype("u2"),
            tri=f,
            range=r,
            q=q.astype("u1"),
            edge=np.flatnonzero(mask).astype("u1"),
            pin=v[idx[mask], :3],
            border=u8(color[idx[mask]]),
        )
        if not p:
            page["frame"] = frames[idx]
        if not np.all(v[:, 12:] == 1):
            page["vc"] = u8(v[idx, 12:])
        if tag == "EQ":
            hi, rr = quant(v[idx, :3], 12)
            page.update(high=bits(hi, 12), range=rr, rgb=u8(color[idx]))
            del page["q"]
        codes.append(page)
    if tag == "E":
        target = np.vstack(res)
        d["scale"] = s = stats(target)
        z = latent(np.random.randn(len(lst), 16) * 0.07)
        y = tt(standard(target, s))
        x = tt(np.vstack(xx))
        own = t.LongTensor(owner)
        h = net(28, y.shape[1], 32)
        fit([h], [z], lambda i: err(h(t.cat([x, qt(z)[own]], 1)) - y, a), steps)
        d.update(weights(h))
        for q, zz in zip(codes, qt8(z)):
            q["code"] = zz
    raw = [pack(q) for q in codes]
    d["offset"] = np.cumsum([0] + [len(x) for x in raw]).astype("u4")
    mid = dict(pages=b"".join(raw))
    for i, f in enumerate(gs[:2]):
        if not p:
            mid["coarse" + str(i)] = enc(f, False, len(v))
            mid["faces" + str(i)] = np.array([len(f)], "u4")
    return stream([d, mid], tag, p)


def page(d, o, p, off=False):
    ids = o["ids"]
    a = 1 if p else 3
    if "code" in o:
        q = o["q"]
        x = np.c_[features(q), np.tile(o["code"].astype("f") / 64, (len(q), 1))]
        y = dq(M(x, d, "h"), d["scale"])
        xyz = dq(q, o["range"])
        if not off:
            xyz[:, 3 - a :] += y[:, :a]
        mat = y[:, a:]
    else:
        xyz = dq(unbits(o["high"], 12, len(ids) * 3).reshape(-1, 3), o["range"])
        mat = o["rgb"].astype("f") / 255
    mask = o["edge"]
    xyz[mask] = o["pin"]
    mat[mask] = o["border"].astype("f") / 255
    if p:
        v = np.zeros((len(ids), 12), "f")
        x = (ids % 64).astype("f")
        y = (ids // 64).astype("f")
        v[:, 0] = x / 63 - 0.5
        v[:, 1] = 0.5 - y / 63
        v[:, 2] = xyz[:, 2]
        v[:, [5, 6, 9]] = 1
        v[:, 10:] = (np.c_[x, y] + 0.5) / 64
    else:
        v = np.c_[xyz, dq(o["frame"], d["basis"])]
    v = colors(v, o["vc"].astype("f") / 255 if "vc" in o else None)
    return ids, v, o["tri"], mat


def partial(f, num, meta=None):
    if meta is None:
        f.seek(0)
        head = f.read(12)
        size = struct.unpack_from("<I", head, 8)[0]
        row = read(head[8:] + f.read(size))[0]
        # pages is the first u8 array in the second typed record
        header = f.read(4 + 3 + 5 + 4)
        assert header[7:12] == b"pages"
        start = f.tell()
        meta = (row, start, head[6])
        cost = start
    else:
        cost = 0
    d, start, p = meta
    a, b = map(int, d["offset"][num : num + 2])
    f.seek(start + a)
    return page(d, read(f.read(b - a))[0], p), meta, cost + b - a


def reconstruct(d, p, off, l):
    v = np.zeros((int(d["size"][0]), 15), "f")
    mat = np.zeros((len(v), 8), "f")
    fs = []
    seen = np.zeros(len(v), bool)
    for a in d["offset"][:-1]:
        idx, w, local, m = page(d, read(d["pages"], int(a))[0], p, off)
        have = seen[idx]
        assert np.array_equal(v[idx[have]], w[have]) and np.array_equal(
            mat[idx[have]], m[have]
        )
        v[idx] = w
        mat[idx] = m
        seen[idx] = True
        fs.append(idx[local].astype("u4"))
    assert seen.all()
    f = np.vstack(fs)
    m = u8(mat.reshape(64, 64, 8) if p else atlas(v, f, mat, 128)[0])
    if l < 2:
        if p:
            _, f, ids = grid(0, 64, l)
            v = v[ids]
        else:
            f = dec(d["coarse" + str(l)].tobytes(), False, int(d["faces" + str(l)][0]))
            v = v[: int(f.max()) + 1]
    return v, f, m
