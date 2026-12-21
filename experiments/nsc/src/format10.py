"""Self-delimiting, little endian typed records. Decoder reads only its byte stream."""

from common import *
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

types = ["u1", "i1", "<u2", "<i2", "<u4", "<f2", "<f4"]


def pack(d):
    out = bytearray()
    for key, a in d.items():
        if a is None:
            continue
        k = key.encode("ascii")
        a = np.frombuffer(a, "u1") if isinstance(a, bytes) else np.ascontiguousarray(a)
        tp = [np.dtype(t) for t in types].index(a.dtype)
        out += (
            bytes([len(k), tp, a.ndim])
            + k
            + np.asarray(a.shape, "<u4").tobytes()
            + a.tobytes()
        )
    return struct.pack("<I", len(out)) + out


def read(b, i=0):
    end = i + 4 + struct.unpack_from("<I", b, i)[0]
    i += 4
    assert end <= len(b)
    d = {}
    while i < end:
        l, t, n = map(int, b[i : i + 3])
        i += 3
        k = bytes(b[i : i + l]).decode()
        i += l
        shape = struct.unpack_from("<" + "I" * n, b, i)
        i += 4 * n
        a = np.frombuffer(b, types[t], int(np.prod(shape)), i).reshape(shape)
        d[k] = a
        i += a.nbytes
    assert i == end
    return d, i


def bits(x, k):
    return np.packbits(
        ((x.ravel()[:, None].astype("u4") >> np.arange(k, dtype="u4")) & 1).astype(
            "u1"
        ),
        bitorder="little",
    )


def unbits(x, k, n):
    return (
        np.unpackbits(x, bitorder="little")[: k * n].reshape(-1, k).astype("i")
        @ (1 << np.arange(k, dtype="i"))
    ).astype("f")


def quant(x, k):
    lo = x.min(0)
    step = np.maximum(np.ptp(x, axis=0), 1e-12) / (2**k - 1)
    return np.rint((x - lo) / step).clip(0, 2**k - 1).astype("u2"), np.stack(
        [lo, step]
    ).astype("f")


def dq(x, s):
    return x.astype("f") * s[1] + s[0]


def fittex(m, a, b):
    return bytes([a, b]) + astc(m[:, :, :4], a) + astc(m[:, :, 4:], b)


def tex(y, n):
    x, r = unastc(y[2:].tobytes(), int(y[0]), n)
    z, r = unastc(r, int(y[1]), n)
    assert not r
    return np.dstack([x, z])


def bil(a, x):
    # normalized [0,1] coordinates, row first
    uv = np.clip(x, 0, 1) * (len(a) - 1)
    i = np.minimum(uv.astype("i"), len(a) - 2)
    d = uv - i
    y, z = i.T
    w, b = d.T
    return (
        ((1 - w) * (1 - b))[:, None] * a[y, z]
        + ((1 - w) * b)[:, None] * a[y, z + 1]
        + (w * (1 - b))[:, None] * a[y + 1, z]
        + (w * b)[:, None] * a[y + 1, z + 1]
    ).astype("f")


def lattice(n):
    return np.indices((n, n)).reshape(2, -1).T.astype("f") / (n - 1)


def chunks(n):
    seen = np.zeros(n * n, bool)
    out = []
    for i in range(3):
        ids = grid(0, n, i)[2]
        new = ids[~seen[ids]]
        out.append(new)
        seen[ids] = True
    return out


def base(v, fs, planar, nb, algo):
    d = [{} for _ in range(3)]
    if planar:
        n = 64
        if algo not in ["D", "DS", "L", "Q", "T", "I"]:
            d[0]["base"] = (
                v[:, 2]
                .reshape(n, n)[
                    np.ix_(*[np.round(np.linspace(0, n - 1, 9)).astype(int)] * 2)
                ]
                .astype("f2")
            )
        return d
    q, scale = quant(v[:, :12], 16)
    q[:, :3], scale[:, :3] = quant(v[:, :3], nb)
    d[0]["box"] = scale
    a = 0
    for j, f in enumerate(fs):
        b = int(f.max()) + 1
        d[j]["nm"] = np.array([b - a, len(f)], "u4")
        d[j]["vb"] = enc(q[a:b], True, b) if b > a else b""
        d[j]["ib"] = enc(f, False, b)
        if not np.all(v[:, 12:] == 1):
            d[j]["vc"] = u8(v[a:b, 12:])
        a = b
    return d


def anchor(d, planar, level=2):
    if planar:
        z = (
            bil(d["base"].astype("f")[..., None], lattice(64)).ravel()
            if "base" in d
            else 0
        )
        return colors(grid(z)[0], None), [grid(0, 64, i)[1] for i in range(level + 1)]
    vs = []
    gs = []
    for i in range(level + 1):
        n, m = map(int, d["nm" + str(i)])
        q = (
            d["vb" + str(i)].view("u2").reshape(-1, 12)
            if "plain" in d
            else dec(d["vb" + str(i)].tobytes(), True, n)
        )
        color = d.get("vc" + str(i))
        v = colors(
            dq(q, d["box"]), color.astype("f") / 255 if color is not None else None
        )
        if "prec" + str(i) in d:
            # Explicitly restore authored position bits for strict topology fallback.
            exact = np.empty((n, 3), "f")
            assert (
                decv(
                    ptr(exact),
                    n,
                    12,
                    d["prec" + str(i)].tobytes(),
                    d["prec" + str(i)].size,
                )
                == 0
            )
            v[:, :3] = exact
        vs.append(v)
        gs.append(
            d["ib" + str(i)].view("u2").astype("u4").reshape(-1, 3)
            if "plain" in d
            else dec(d["ib" + str(i)].tobytes(), False, m)
        )
    return np.vstack(vs), gs


def merge(ds):
    return {
        (
            k + str(i) if k in ["vb", "ib", "nm", "vc", "r", "sf", "geom", "mat"] else k
        ): a
        for i, row in enumerate(ds)
        for k, a in row.items()
    }


def merged(parts):
    return merge([read(pack(d))[0] for d in parts])


def stream(parts, mode, planar):
    return struct.pack(
        "<4s2sBB", b"S10a", mode.encode(), planar, len(parts)
    ) + b"".join(pack(p) for p in parts)


def parse(b):
    magic, tag, p, l = struct.unpack_from("<4s2sBB", b)
    assert magic == b"S10a"
    a = []
    i = 8
    ends = []
    while i < len(b):
        d, i = read(b, i)
        a.append(d)
        ends.append(i)
    assert len(a) <= l
    return tag.rstrip(b"\0").decode(), p, merge(a), ends


def M(x, d, k):
    a, b, c, e = [d[k + str(i)].astype("f") for i in range(4)]
    return np.maximum(x @ a + b, 0) @ c + e


def patchx(v, plane, z):
    if plane:
        xy = (v[:, 10:12][:, ::-1] * 64 - 0.5) / 63
        uv = xy * (len(z) - 1)
        return np.c_[bil(z, xy), np.sin(2 * np.pi * uv), np.cos(2 * np.pi * uv)]
    return np.c_[z, v[:, :3]]


def tri(v, box):
    a = (v[:, :3] - box[0]) / box[1]
    return np.stack([a[:, [0, 1]], a[:, [1, 2]], a[:, [2, 0]]])


def lookup(v, d):
    return np.hstack(
        [bil(a.astype("f") / 64, xy) for a, xy in zip(d["planes"], tri(v, d["extent"]))]
    )


def neigh(prev, idx, x, gridcase):
    # kd-tree finds parents only in decoded anchors. Average plus local range, 4 neighbors.
    a = x[:, :2] if gridcase else x[:, :3]
    r, j = cKDTree(a[prev]).query(a[idx], k=4, workers=1)
    w = (r + 1e-7) ** -1
    w /= w.sum(1, keepdims=True)
    return np.asarray(prev)[j], w.astype("f")


def context(y, nb):
    j, w = nb
    h = y[j]
    u = (h * w[:, :, None]).sum(1)
    return u, np.c_[u, h.max(1) - h.min(1)]


def groups(d, p, l=2):
    if p:
        return chunks(64)[: l + 1]
    ids = []
    k = 0
    for i in range(l + 1):
        n = int(d["nm" + str(i)][0])
        ids.append(np.arange(k, k + n))
        k += n
    return ids


def predD(y, prev, idx, v, p, d, neural):
    if not len(prev):
        return np.zeros((len(idx), y.shape[1]), "f")
    avg, x = context(y, neigh(prev, idx, v, p))
    return avg + (M(x, d, "h") if neural else 0)


def progressive(v, d, p, l, neural):
    val = np.zeros((len(v), len(d["scale"][0])), "f")
    prev = np.empty(0, "i")
    for j, idx in enumerate(groups(d, p, l)):
        y = predD(val, prev, idx, v, p, d, neural)
        for s, k in enumerate(d["depth"]):
            k = int(k)
            a = val.shape[1] - 8
            key = ("geom" if s == 0 else "mat") + str(j)
            sub = slice(0, a) if s == 0 else slice(a, None)
            f = d["sf" + str(j)][sub]
            y[:, sub] += (
                unbits(d[key], k, len(idx) * len(f)).reshape(len(idx), -1)
                - (2 ** (k - 1) - 1)
            ) * f
        val[idx] = y
        prev = np.r_[prev, idx]
    return dq(val, d["scale"])


def rvq(d, n):
    x = np.zeros((n, d["scale"].shape[1]), "f")
    l = 0
    for j, k in enumerate(d["stages"]):
        q = d["book" + str(j)].astype("f")
        b = unbits(d["idx" + str(j)], 4, n * int(k)).astype("i").reshape(n, -1)
        x[:, l : l + q.shape[2]] = q[np.arange(len(q)), b].sum(1)
        l += q.shape[2]
    return x


def infer(tag, d, v, p, l=2):
    n = len(v)
    a = 1 if p else 3
    if tag[0] == "A":
        z = d["latent"].astype("f") / 64
        return dq(np.c_[M(z, d, "g"), M(z, d, "m")], d["scale"])
    if tag == "B":
        x = lookup(v, d)
    if tag == "C":
        x = patchx(v, p, d["ctrl"].astype("f") / 64)
    if tag[0] in "BC":
        return dq(M(x, d, "h"), d["scale"])
    if tag[0] in "DL":
        return progressive(v, d, p, l, tag[0] == "D")
    if tag[0] == "F":
        x = rvq(d, n)
        if tag == "FS":
            r = np.c_[M(x[:, :a], d, "g"), M(x[:, a:], d, "m")]
        else:
            r = M(x, d, "h")
        return dq(x + r, d["scale"])
    if tag == "U":
        k = d["depth"][0]
        x = unbits(d["scalar"], int(k), n * (a + 8)).reshape(n, -1)
        return dq(x, d["scale"])
    raise ValueError(tag)


def explicit(d, p):
    z = np.zeros(4096, "f")
    for i, idx in enumerate(chunks(64)):
        diff = unbits(d["geom" + str(i)], int(d["depth"][0]), len(idx))
        if i and "lift" in d:
            ids = np.concatenate(chunks(64)[:i])
            pred = bilinear_parent(z, i)
            diff = np.mod(diff + np.rint(pred), 2 ** int(d["depth"][0]))
        z[idx] = diff
    return dq(z, d["scale"])


def bilinear_parent(y, i):
    t = coord(64, i - 1)
    q = np.indices((64, 64)).reshape(2, -1).T[chunks(64)[i]]
    c = np.interp(q, t, np.arange(len(t))) / (len(t) - 1)
    return bil(y.reshape(64, 64)[np.ix_(t, t)][..., None], c).ravel()


def ntc(d, n):
    x = d["latent"].astype("f") / 127
    return u8(
        M(np.c_[x, x[:, :4] ** 2], d, "h")
        .reshape(n // 4, n // 4, 4, 4, 8)
        .transpose(0, 2, 1, 3, 4)
        .reshape(n, n, 8)
    )


def decode(b, off=False, level=2):
    tag, p, d, ends = parse(b)
    n = 64 if p else 128
    l = min(level, len(ends) - 1) if tag[0] in "DL" else level
    if tag in ["E", "EQ"]:
        from cluster import reconstruct

        v, f, m = reconstruct(d, p, off, l)
        return v, f, m, emit(d)
    v, fs = anchor(d, p, min(len(ends) - 1, 2))
    if tag in ["Q", "T", "I"]:
        if p:
            v[:, 2] = explicit(d, p)
        if "detail" in d:
            m = np.dstack(
                [unastc(d["rgb"].tobytes(), int(d["foot"][0]), n)[0], d["detail"]]
            )
        else:
            m = tex(d["astc"], n) if tag != "I" else ntc(d, n)
    else:
        coarse = v[:, :3].copy()
        y = infer(tag, d, v, p, len(ends) - 1)
        a = y.shape[1] - 8
        if off and tag[0] == "D":
            v[:, 3 - a : 3] += progressive(v, d, p, len(ends) - 1, False)[:, :a]
        if not off:
            v[:, 3 - a : 3] += y[:, :a]
            if "extra" in d:
                vec = v[:, 3 - a : 3].copy().reshape(-1)
                r = float(d["radius"][0])
                streambits = np.unpackbits(d["extra"], bitorder="little")
                for pos in range(0, len(streambits), len(vec)):
                    sign = streambits[pos : pos + len(vec)].astype("f") * 2 - 1
                    vec[: len(sign)] += r * sign
                    r *= 0.5
                v[:, 3 - a : 3] = vec.reshape(-1, a)
            if "fix" in d:
                k = int(d["kf"][0])
                e = unbits(d["fix"], k, len(v) * a).reshape(-1, a)
                v[:, 3 - a : 3] += (e - (2 ** (k - 1) - 1)) * d["unit"]
        if not p:
            # Identical coarse positions use the lowest ID for the position branch.
            _, j, r = np.unique(coarse, axis=0, return_index=True, return_inverse=True)
            v[:, :3] = v[j[r.ravel()], :3]
            if "pinID" in d:
                mid = d["pinID"]
                take = mid < len(v)
                v[mid[take], :3] = dq(d["pinXYZ"][take], d["precise"])
        if p:
            ids = grid(0, 64, len(ends) - 1)[2]
            m = u8(y[ids, a:].reshape(len(coord(64, len(ends) - 1)), -1, 8))
            if len(m) != 64:
                m = u8(bil(m / 255.0, lattice(64)).reshape(64, 64, 8))
        else:
            m = u8(atlas(v, fs[-1], y[:, a:], 128)[0])
        if "tail" in d:
            m = u8(m / 255.0 + (tex(d["tail"], n) / 255.0 - 0.5) * 2)
    if p:
        v = v[grid(0, 64, l)[2]]
    else:
        v = v[: int(fs[l].max()) + 1]
    return v, fs[l], m, emit(d)


def emit(d):
    return unastc(d["glow"].tobytes(), 6, 128)[0][:, :, :3] if "glow" in d else None
