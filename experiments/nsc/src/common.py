"""Meshoptimizer bindings and standalone three-prefix geometry codecs. All streams little endian."""

import numpy as np, json, struct, ctypes as c, io
from pathlib import Path
from PIL import Image
from functools import lru_cache


MO = c.CDLL("./bin/libmeshoptimizer.so")
P = c.c_void_p
U = c.c_size_t
I = c.c_int
F = c.c_float


def fn(name, ret, *args):
    f = getattr(MO, "meshopt_" + name)
    f.restype = ret
    f.argtypes = list(args)
    return f


vbnd = fn("encodeVertexBufferBound", U, U, U)
ibnd = fn("encodeIndexBufferBound", U, U, U)
encv = fn("encodeVertexBuffer", U, P, U, P, U, U)
enci = fn("encodeIndexBuffer", U, P, U, P, U)
decv = fn("decodeVertexBuffer", I, P, U, U, P, U)
deci = fn("decodeIndexBuffer", I, P, U, U, P, U)
cache = fn("optimizeVertexCache", None, P, P, U, U)
simp = fn("simplifyWithAttributes", U, P, P, U, P, U, U, P, U, P, U, P, U, F, I, P)


def ptr(x):
    assert x.flags.c_contiguous
    return x.ctypes.data


def enc(x, vert, n):
    w = x.strides[0]
    l = vbnd(len(x), w) if vert else ibnd(x.size, n)
    b = c.create_string_buffer(l)
    m = encv(b, l, ptr(x), len(x), w) if vert else enci(b, l, ptr(x), x.size)
    assert m > 0
    return b.raw[:m]


def dec(b, vert, n):
    a = np.empty((n, 12), "u2") if vert else np.empty((n, 3), "u4")
    if n:
        assert (
            decv(ptr(a), n, 24, b, len(b))
            if vert
            else deci(ptr(a), 3 * n, 4, b, len(b))
        ) == 0
    return a


def sheet(n):
    return "_" in n or n in ["plate", "wall", "leather", "wave"]


def u8(x):
    return (np.clip(x, 0, 1) * 255).round().astype("u1")


def img(d, bin, info):
    assert info.get("texCoord", 0) == 0 and not info.get("extensions")
    i = d["textures"][info["index"]]["source"]
    v = d["bufferViews"][d["images"][i]["bufferView"]]
    a = v.get("byteOffset", 0)
    im = Image.open(io.BytesIO(bin[a : a + v["byteLength"]])).convert("RGB")
    return np.asarray(im.resize((128, 128), Image.Resampling.BOX))


def load(n):
    if sheet(n):
        x = np.load("inputs/" + n + ".npz")["x"]
        xy = x[..., 4:6]
        xy *= 2 * np.maximum(0, 1 - (xy**2).sum(-1, keepdims=True)) ** 0.5
        mat = u8(
            np.dstack([x[..., 1:4], x[..., 7], 0.5 + 0.5 * xy, x[..., 6], x[..., 8]])
        )
        return x[..., 0].copy(), None, mat, None
    b = Path("inputs/" + n + ".glb").read_bytes()
    l = struct.unpack_from("<I", b, 12)[0]
    d = json.loads(b[20 : 20 + l])
    bin = b[28 + l :]
    assert len(d["meshes"]) == len(d["materials"]) == 1
    pr = d["meshes"][0]["primitives"][0]
    m = d["materials"][0]
    p = m["pbrMetallicRoughness"]

    def acc(i):
        a = d["accessors"][i]
        v = d["bufferViews"][a["bufferView"]]
        typ = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        return np.ndarray(
            (a["count"], k),
            typ,
            bin,
            v.get("byteOffset", 0) + a.get("byteOffset", 0),
            strides=(
                v.get("byteStride", k * np.dtype(typ).itemsize),
                np.dtype(typ).itemsize,
            ),
        ).copy()

    v = np.hstack(
        [
            acc(pr["attributes"][a])
            for a in ["POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"]
        ]
    )
    f = acc(pr["indices"]).reshape(-1, 3).astype("u4")
    assert (
        v.shape[1] == 12
        and len(np.unique(f)) == len(v)
        and (np.abs(v[:, 9]) == 1).all()
    )
    rgb = img(d, bin, p["baseColorTexture"])
    normal = img(d, bin, m["normalTexture"])
    mr = img(d, bin, p["metallicRoughnessTexture"])
    ao = (
        img(d, bin, m["occlusionTexture"])[..., 0]
        if "occlusionTexture" in m
        else np.full((128, 128), 255, "u1")
    )
    emissive = img(d, bin, m["emissiveTexture"]) if "emissiveTexture" in m else None
    return v, f, np.dstack([rgb, ao, normal[..., :2], mr[..., 1:]]), emissive


def indices(k):
    j, i = np.mgrid[0 : k - 1, 0 : k - 1]
    a = j * k + i
    return (
        np.stack((a, a + k, a + k + 1, a, a + k + 1, a + 1), -1)
        .reshape(-1, 3)
        .astype("u4")
    )


def optimize(v, f):
    pos = v[:, :3].copy()
    at = v[:, [3, 4, 5, 10, 11]].copy()
    w = np.array([0.15, 0.15, 0.15, 0.4, 0.4], "f")
    groups = [f]
    for ratio in [0.5, 0.25]:
        src = groups[0]
        a = np.empty_like(src)
        k = simp(
            ptr(a),
            ptr(src),
            src.size,
            ptr(pos),
            len(v),
            12,
            ptr(at),
            20,
            ptr(w),
            5,
            None,
            int(len(f) * ratio) * 3,
            1.0,
            0,
            None,
        )
        groups.insert(0, a[: k // 3].copy())
    reordered = []
    for ff in groups:
        a = np.empty_like(ff)
        cache(ptr(a), ptr(ff), ff.size, len(v))
        reordered.append(a)
    allids = np.concatenate(reordered).ravel()
    ids, j = np.unique(allids, return_index=True)
    order = ids[j.argsort()]
    inv = np.empty(len(v), "u4")
    inv[order] = np.arange(len(v))
    return v[order], [inv[g] for g in reordered], order


from astc_encoder import (
    ASTCConfig,
    ASTCContext,
    ASTCImage,
    ASTCProfile,
    ASTCSwizzle,
    ASTCType,
)

import gzip, time

SW = ASTCSwizzle.from_str("RGBA")


@lru_cache(None)
def ctx(d):
    return ASTCContext(ASTCConfig(ASTCProfile.LDR, d, d, 1, 45.0), 1)


def astc(x, d):
    h, w = x.shape[:2]
    assert x.shape[-1] == 4 and x.dtype == np.uint8
    b = ctx(d).compress(ASTCImage(ASTCType.U8, w, h, data=x.tobytes()), SW)
    assert len(b) == alen(w, d)
    return b


def alen(w, d):
    return ((w + d - 1) // d) ** 2 * 16


def unastc(b, d, w):
    n = alen(w, d)
    im = ASTCImage(ASTCType.U8, w, w)
    ctx(d).decompress(b[:n], im, SW)
    return np.frombuffer(im.data, "u1").reshape(w, w, 4), b[n:]


def shrink(x):
    h = len(x) // 2
    return x.reshape(h, 2, h, 2, -1).mean((1, 3), dtype="f")


def mips(x):
    chain = [x]
    while len(chain[-1]) > 1:
        a = shrink(chain[-1])
        chain.append(np.rint(a).astype("u1") if x.dtype == np.uint8 else a)
    return chain


def rgbaxyz(e):
    return np.dstack((e, np.full(e.shape[:2], 255, "u1")))


def norm(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def ps(x):
    return -10 * np.log10(max(1e-15, np.mean(np.square(x.astype("d")))))


def sample(im, uv):
    from scipy.ndimage import map_coordinates

    return np.stack(
        [
            map_coordinates(x, (uv[:, ::-1] * len(im) - 0.5).T, order=1, mode="nearest")
            for x in im.transpose(2, 0, 1)
        ],
        1,
    )


def coord(n, level):
    return np.unique(np.r_[0 : n : 2 ** (2 - level), n - 1])


def grid(z, n=64, level=2):
    t = coord(n, level)
    y, x = np.meshgrid(t, t, indexing="ij")
    ids = (y * n + x).ravel()
    v = np.zeros((len(ids), 12), "f")
    v[:, 0] = x.ravel() / (n - 1) - 0.5
    v[:, 1] = 0.5 - y.ravel() / (n - 1)
    v[:, 2] = np.broadcast_to(z, (n * n,))[ids]
    v[:, [5, 6, 9]] = 1
    v[:, 10:] = (np.c_[x.ravel(), y.ravel()] + 0.5) / n
    return v, indices(len(t)), ids


def colors(v, col):
    return np.c_[v, col if col is not None else np.ones((len(v), 3), "f")].astype("f")


def rock():
    p = Path("inputs/rock_07")
    d = json.load(open(p / "rock_07.gltf"))
    buf = (p / "rock_07.bin").read_bytes()

    def acc(i, k):
        a = d["accessors"][i]
        off = d["bufferViews"][a["bufferView"]].get("byteOffset", 0)
        return (
            np.frombuffer(buf, "f" if i != 4 else "u2", k * a["count"], off)
            .reshape(-1, k)
            .copy()
        )

    v, n, uv, f, col = (
        acc(1, 3),
        acc(2, 3),
        acc(3, 2),
        acc(4, 1).reshape(-1, 3).astype("u4"),
        acc(0, 4)[:, :3],
    )
    a, b, j = f.T
    e, h = v[b] - v[a], v[j] - v[a]
    i, k = uv[b] - uv[a], uv[j] - uv[a]
    den = i[:, 0] * k[:, 1] - k[:, 0] * i[:, 1]

    def add(t):
        q = np.zeros_like(v)
        for idx in f.T:
            np.add.at(q, idx, t / np.where(abs(den) > 1e-12, den, 1)[:, None])
        return q

    x = add(e * k[:, 1:] - h * i[:, 1:])
    x = norm(x - n * (x * n).sum(1, keepdims=True))
    y = add(h * i[:, :1] - e * k[:, :1])
    side = np.where((np.cross(n, x) * y).sum(1) < 0, -1, 1)
    nm, rgb, mr = [
        np.asarray(Image.open(p / m["uri"]).convert("RGB")) for m in d["images"]
    ]
    return (
        np.c_[v, n, x, side, uv].astype("f"),
        f,
        np.dstack(
            [
                rgb,
                np.full(rgb.shape[:2], 255, "u1"),
                nm[:, :, :2],
                mr[:, :, 1],
                mr[:, :, 1] * 0,
            ]
        ),
        col,
    )


def reduce(a, s):
    k = len(a) // s
    return np.round(a.reshape(s, k, s, k, -1).mean((1, 3))).astype("u1")


def dataset(name, full=False):
    col = em = None
    if sheet(name):
        n = 256 if full else 64
        if name == "wave":
            y, x = np.mgrid[:256, :256] / 255
            h = (
                0.013 * np.cos(9 * x + 2 * y) * np.sin(9 * y)
                + 0.003 * np.sin(36 * x) * np.cos(40 * y)
            ).astype("f")
            dy, dx = np.gradient(h * 255)
            no = norm(np.dstack([-dx, dy, x * 0 + 1]))
            m = u8(
                np.dstack(
                    [
                        0.53 + 12 * h,
                        0.39 + 8 * h,
                        0.26 + 6 * h,
                        0.9 + h,
                        (no[:, :, :2] + 1) / 2,
                        0.47 + 10 * h,
                        x * 0,
                    ]
                )
            )
        else:
            h, _, m, _ = load(
                dict(
                    plate="metal_plate_02",
                    wall="brick_wall_003",
                    leather="fabric_leather_01",
                )[name]
            )
        k = 256 // n
        v, f, _ = grid(h.reshape(n, k, n, k).mean((1, 3)).ravel(), n)
        faces = [grid(0, n, l)[1] for l in range(3)]
        return colors(v, None), faces, reduce(m, n), None
    if name == "rock":
        v, f, m, col = rock()
        m = m if full else reduce(m, 128)
    elif name == "foil":
        a, _, _ = grid(0, 32)
        a[:, 0] *= 0.65
        a[:, 2] = 0.009 * np.sin(9 * a[:, 0])
        b = a.copy()
        b[:, 2] += 0.00035
        a[0, 2] = -0.17
        b[0, 2] = 0.17
        v = np.vstack([a, b])
        f = indices(32)
        f = np.vstack([f, f + 1024])
        m = reduce(rock()[2], 128)
    else:
        v, f, m, em = load(name)
    v, groups, order = optimize(v, f)
    return colors(v, col[order] if col is not None else None), groups, m, em


bake = c.CDLL("./bin/raster.so").bake
bake.argtypes = [P, P, c.c_int, P, c.c_int, P, P]
bake.restype = None


def atlas(v, f, mat, s):
    a = np.ascontiguousarray(v[:, :12], "f")
    b = np.ascontiguousarray(f, "u4")
    m = np.ascontiguousarray(mat, "f")
    out = np.full((s, s, 8), 0.5, "f")
    hits = np.zeros((s, s), "i")
    bake(ptr(a), ptr(b), len(b), ptr(out), s, ptr(m), ptr(hits))
    return out, hits
