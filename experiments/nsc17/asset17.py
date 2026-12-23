"""NSC17 pilot. Fixed topology, matched surface observations and charged Q16 exports."""

from pathlib import Path
import os, sys, json, zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nsc16"))
from common16 import (
    M,
    S,
    C,
    E,
    J,
    GS,
    save,
    read,
    require,
    digest_arrays,
    oct_encode,
    with_frames,
    check_source,
    torch,
)
import match16 as U
from samples15 import shade


ASSET = "Whirlwind-4K"
TRAIN = (0.0, 0.052, 0.101, 0.31, 0.369, 0.45, 0.50, 0.56, 0.735, 0.96, 1.0)
VAL = (0.20, 0.60, 0.78)
TEST = (0.137, 0.413, 0.687, 0.913)
OLD = (0.25, 0.65, 0.85)


def split_check():
    require(all(abs(a - b) > 0.03 for a in TRAIN for b in VAL + TEST + OLD), "training pose leak")
    require(all(abs(a - b) > 0.06 for a in VAL for b in TEST), "validation pose leak")
    require(not set(VAL) & set(TEST), "time overlap")


split_check()


def count(sc):
    return sum(len(p.faces) for p in M.parts(sc))


def write_npz(path, **items):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **items)
    os.replace(tmp, path)


def raw_base(src, mo, d):
    ps = M.decode_base(C.thaw(d), mo)
    return S.regroup(src, [M.build(p, p.pos) for p in ps])


def limits(sc):
    out = []
    for p in M.parts(sc):
        ed = np.sort(np.stack((p.faces, np.roll(p.faces, -1, 1)), 2).reshape(-1, 2), axis=1)
        ed, n = np.unique(ed, axis=0, return_counts=True)
        r = np.zeros(len(p.pos), "f4")
        lengths = np.linalg.norm(p.pos[ed[:, 0]] - p.pos[ed[:, 1]], axis=1)
        ii = ed.ravel()
        val = np.repeat(lengths, 2)
        order = np.lexsort((val, ii))
        k = np.bincount(ii)
        r[:] = val[order[k.cumsum() - (k + 1) // 2]] * 0.25
        r[ed[n != 2].ravel()] = 0
        _, i, c = np.unique(p.pos, axis=0, return_inverse=True, return_counts=True)
        r[c[i.ravel()] > 1] = 0
        if len(p.faces) < 64:
            r[:] = 0
        out.append(r)
    return np.concatenate(out)[:, None]


def shape(src, mo, adaptive=False, ratio=0.25):
    """Allocate protected components first. AR adds attribute error and a curvature budget."""
    import ctypes as ct

    parts = M.parts(src)
    cap = int(count(src) * ratio)
    labs = [S.components(p, True) for p in parts]

    def attr_cost(p):
        a, b, c = p.normals[p.faces].transpose(1, 0, 2)
        return float(np.linalg.norm(a - b, axis=1).mean() + np.linalg.norm(b - c, axis=1).mean())

    cost = np.array([attr_cost(p) for p in parts])
    mult = np.clip((cost + 0.12) / (np.median(cost) + 0.12), 0.70, 1.4) if adaptive else np.ones(len(parts))

    def reduced(p, r):
        if r >= 1:
            return p.faces
        if not adaptive:
            return M.simplify(p, mo, r, False)
        f = np.ascontiguousarray(p.faces, np.uint32)
        v = np.ascontiguousarray(p.pos, np.float32)
        attr = np.ascontiguousarray(np.c_[p.uv0, p.normals], np.float32)
        weights = np.array([0.25, 0.25, 0.07, 0.07, 0.07], "f4")
        dst = np.empty_like(f)
        fn = mo.lib.meshopt_simplifyWithAttributes
        P, N = ct.c_void_p, ct.c_size_t
        fn.argtypes = [P, P, N, P, N, N, P, N, P, N, P, N, ct.c_float, ct.c_uint, P]
        fn.restype = N
        k = fn(
            dst.ctypes.data,
            f.ctypes.data,
            f.size,
            v.ctypes.data,
            len(v),
            12,
            attr.ctypes.data,
            20,
            weights.ctypes.data,
            5,
            None,
            3 * max(1, round(len(f) * r)),
            1e6,
            0,
            None,
        )
        require(k and k % 3 == 0, "invalid AR output")
        return dst[: k // 3]

    def build(r):
        rows = []
        ps = []
        high = []
        ids = []
        numbers = {}
        for j, (p, l) in enumerate(zip(parts, labs)):
            f = reduced(
                p,
                1.0
                if len(p.faces) <= 1600 or src.materials[p.material_id].normal_img is None
                else r * mult[j],
            )
            mask = ~np.isin(l[p.faces[:, 0]], l[f].ravel())
            for hf, lf in [(p.faces[~mask], f), (p.faces[mask], p.faces[mask])]:
                if not len(hf):
                    continue
                num = numbers.get(p.mesh_id, 0)
                numbers[p.mesh_id] = num + 1
                high.append(S.replace(p, faces=hf, prim_id=num))
                ps.append(S.replace(p, faces=lf, prim_id=num))
                ids.append(np.unique(lf))
                lost = np.setdiff1d(l[hf[:, 0]], l[lf].ravel())
                require(not len(lost), "component loss")
                rows.append(dict(part=j, source=len(hf), draw=len(lf), lost=len(lost)))
        return sum(len(p.faces) for p in ps), ps, high, ids, rows

    lo, hi = 0.01, 0.8
    best = None
    for step in range(13):
        r = ratio if not step else (lo + hi) / 2
        item = build(r)
        if item[0] <= cap:
            lo = r
            if best is None or best[0] < item[0]:
                best = item
        else:
            hi = r
        if best and best[0] >= cap - 3:
            break
    require(best is not None, "no protected topology at requested draw cap")
    nf, ps, high, ids, rows = best
    d = C.freeze(M.encode_base(S.regroup(src, ps), mo, 1))
    low = raw_base(src, mo, d)
    require(count(low) == nf and sum(i["source"] for i in rows) == count(src), "partition mismatch")
    return S.regroup(src, high), low, ids, rows


def controls(src, mo):
    d, ids, _, _ = S.simplify(src, mo, 1.0, 0, False, False)
    base = raw_base(src, mo, d)
    octets = {str(i): oct_encode(p.normals[k]) for i, (p, k) in enumerate(zip(M.parts(src), ids))}
    plain = with_frames(base, C.freeze(octets))
    # Tangent and position/skin repairs use only rest and training poses.
    flags = [np.zeros(len(p.pos), bool) for p in M.parts(plain)]
    for it in range(12):
        old = sum(x.sum() for x in flags)
        fixed = apply_fixes(src, plain, flags, ids)
        for t in (None, 0.0, 0.31, 0.50, 0.735, 1.0):
            pairs = zip(GS.evaluate_posed_primitives(src, t), GS.evaluate_posed_primitives(fixed, t))
            for a, b in pairs:
                i = next(j for j, p in enumerate(M.parts(plain)) if (p.mesh_id, p.prim_id) == b["key"])
                f = b["faces"]
                require(
                    np.array_equal(np.sort(ids[i][f], axis=1), np.sort(a["faces"], axis=1)), "full remap"
                )
                ref = E.area_vector((a["pos"].astype("f8"), a["faces"]))
                test = E.area_vector((b["pos"].astype("f8"), f))
                bad = (ref * test).sum(1) < 0.2 * (ref * ref).sum(1)
                flags[i][f[bad].ravel()] = True
        if old == sum(x.sum() for x in flags):
            break
    else:
        raise ValueError("unstable full repair mask")
    extra = {}
    for i, (a, p, k, mask) in enumerate(zip(M.parts(src), M.parts(plain), ids, flags)):
        tangent = a.tangents[k]
        b = (np.sum(p.tangents[:, :3] * tangent[:, :3], axis=1) < 0.99) | (
            p.tangents[:, 3] != tangent[:, 3]
        )
        extra["ti" + str(i)] = np.flatnonzero(b).astype("i4")
        extra["t" + str(i)] = tangent[b].astype("f4")
        extra["vi" + str(i)] = np.flatnonzero(mask).astype("i4")
        extra["v" + str(i)] = a.pos[k[mask]]
        if p.weights is not None:
            extra["w" + str(i)] = a.weights[k[mask]]
    return d, octets, extra


def apply_fixes(src, plain, flags, ids):
    ps = []
    for a, p, k, b in zip(M.parts(src), M.parts(plain), ids, flags):
        v = p.pos.copy()
        v[b] = a.pos[k[b]]
        w = None if p.weights is None else p.weights.copy()
        if w is not None:
            w[b] = a.weights[k[b]]
        ps.append(S.replace(p, pos=v, weights=w))
    return S.regroup(plain, ps)


def save_model(path, sc, mo, bank, tag, base=None, **sections):
    meta, rig = S.metadata(sc)
    meta.update(format="NSC17.1", tag=tag, bank=bank, experiment=dict(variant="B"))
    base = base or C.freeze(M.encode_base(sc, mo, 1))
    C.pack(path, meta, dict(base=base, rig=rig, **{k: C.freeze(v) for k, v in sections.items()}))


def decode(path, mo):
    meta, raw = C.unpack(path)
    require(meta["format"] == "NSC17.1", "bad format")
    ps = M.decode_base(raw["base"], mo)
    sc = C.restore_scene(meta, [M.build(p, p.pos) for p in ps], raw["rig"], {})
    if "oct" in raw:
        sc = with_frames(sc, C.freeze(raw["oct"]))
    if "extra" in raw:
        e = raw["extra"]
        for i, p in enumerate(M.parts(sc)):
            s = str(i)
            ii = e["vi" + s]
            p.pos[ii] = e["v" + s]
            if p.weights is not None:
                p.weights[ii] = e["w" + s]
            p.tangents[e["ti" + s]] = e["t" + s]
    net = None
    if "res" in raw:
        from types import SimpleNamespace

        x = raw["res"]["grid"]
        require(x.dtype == np.int8 and x.shape[-1] == 4, "bad residual")
        head = torch.nn.Linear(4, 4)
        head.load_state_dict({k: torch.from_numpy(raw["res"][k].astype("f4")) for k in ("weight", "bias")})
        net = SimpleNamespace(grid=torch.from_numpy(x.astype("f4") / 127), mat=head)
    return sc, net, meta


def gather(sc, low, ids, folder, fn, npoints, bankname="rebake.textures"):
    """Two-way native UV correspondence. Save high/low barycentrics for pose replay."""
    src, ps = M.parts(sc), M.parts(low)
    mapping = S.weights(sc)
    images = sorted(set(m.normal_img for m in sc.materials if m.normal_img is not None))
    rows = []
    parts = []
    samples = []
    offset = 0
    highstart = np.cumsum([0] + [len(p.pos) for p in src])
    scales = np.array([sc.materials[p.material_id].normal_scale for p in src], "f4")

    def bake(im, xy):
        nonlocal offset
        g = images.index(im)
        h, w = xy.shape[:2]
        pp = [i for i, p in enumerate(src) if mapping[p.material_id] == g]
        require(np.all(scales[pp] == 1), "non-unit normal scale")
        vs, fs, indices = U.buffers(src, ps, ps, ids, [0] * len(ps), pp)
        mask = np.zeros(w * h, "u1")
        if npoints:
            pix = np.random.default_rng(2027 + g).integers(0, w * h, size=npoints)
            mask[pix] = 1
        baked, raw, stats, tot = U.match(fn, vs, fs, xy, scales, mask.reshape(h, w))
        if not npoints:
            return baked
        addr, hi, lo = raw[:, :3].T
        bar = raw.view("f4")[:, 3:]
        frame, hb = U.required_coordinates(vs[0], fs[0], hi, bar[:, :2])
        _, lb = U.required_coordinates(vs[1], fs[1], lo, bar[:, 2:])
        part = fs[0][hi, 3].astype("i8")
        require(np.array_equal(part, fs[1][lo, 3]), "cross-part pair")
        goal = shade(xy.reshape(-1, 2)[addr].astype("f4") * (2 / 255) - 1, frame[:, :3], frame[:, 3:], 1.0)
        hi_ix = np.vstack([src[i].faces.astype("i8") + highstart[i] for i in pp])[hi]
        uv = np.c_[(addr % w + 0.5) / w, (addr // w + 0.5) / h].astype("f4")
        mat = np.zeros((len(uv), 5), "f4")
        grad = np.zeros((len(uv), 2, 5), "f4")
        for i in pp:
            sel = part == i
            m = sc.materials[src[i].material_id]
            occ = int(stats[i, 0])
            hit = int(stats[i, 5])
            parts.append(dict(primitive=i, group=g, uses=occ, matched=hit, samples=int(sel.sum())))
            require(not occ or (hit / occ >= 0.70 and sel.any()), "poor correspondence " + str(parts[-1]))

            def extract(u):
                rgb = U.lookup_image(sc, m.base_img, u)
                base = (
                    np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                    * m.base_color_factor[:3]
                )
                mr = U.lookup_image(sc, m.mr_img, u)[:, 1:3] * [m.roughness_factor, m.metallic_factor]
                return np.c_[base, mr]

            mat[sel] = extract(uv[sel])
            for k in range(2):
                du = np.eye(2)[k] / [w, h]
                grad[sel, k] = (extract((uv[sel] + du) % 1) - extract((uv[sel] - du) % 1)) * 0.5
            sc._img_cache.clear()
        rows.append(dict(image=im, group=g, w=w, h=h, samples=len(addr), **tot))
        samples.append(
            dict(
                face=indices[lo],
                bary=lb.astype("f4"),
                hi=hi_ix,
                hb=hb.astype("f4"),
                uv=uv,
                goal=goal.astype("f4"),
                mat=mat,
                grad=grad,
                addr=addr.astype("i8") + offset,
                pix=addr.astype("i8"),
                group=np.full(len(addr), g, "i8"),
            )
        )
        offset += w * h
        return baked

    path = folder / bankname
    require(not path.exists(), "destination exists")
    bank = S.texture_bank(sc, path, bake)
    if not npoints:
        return bank
    require(len(samples) == len(images) and all(len(b["uv"]) for b in samples), "missing samples")
    data = {k: np.concatenate([b[k] for b in samples]) for k in samples[0]}
    data["test"] = U.address_test(data["addr"])
    E.writer(folder / "coverage.csv", parts)
    E.writer(folder / "groups.csv", rows)
    return bank, data


def image_samples(path, data):
    n = len(data["uv"])
    xy = np.zeros((n, 2), "f4")
    dx = np.zeros((n, 2, 2), "f4")
    size = np.zeros((n, 2), "f4")
    with zipfile.ZipFile(path) as z:
        layout = json.loads(z.read("manifest.json"))["layout"]
        images = [i for i, (fmt, *_) in enumerate(layout) if fmt == "bc5"]
        for g, im in enumerate(images):
            sel = data["group"] == g
            img = S.load_image(z, layout, im)[:, :, :2]
            h, w = img.shape[:2]
            p = data["pix"][sel]
            y, x = p // w, p % w
            xy[sel] = img[y, x].astype("f4") * (2 / 255) - 1
            dx[sel, 0] = (img[y, (x + 1) % w].astype("f4") - img[y, (x - 1) % w].astype("f4")) / 255
            dx[sel, 1] = (img[(y + 1) % h, x].astype("f4") - img[(y - 1) % h, x].astype("f4")) / 255
            size[sel] = [w, h]
    require((size > 0).all(), "incomplete BC5 sampling")
    return xy, dx, size


def pose_pack(sc, low, data, times):
    ps = M.parts(low)

    def positions(scene, t, override=None):
        obs = GS.evaluate_posed_primitives(scene, t, override)
        table = {p["key"]: p["pos"] for p in obs}
        require(len(obs) == len(table) == len(M.parts(scene)), "instancing needs explicit pose bindings")
        return np.vstack([table[p.mesh_id, p.prim_id] for p in M.parts(scene)])

    affine = []
    target = []
    for t in times:
        rest = positions(low, t)
        columns = []
        for k in range(3):
            x = {(p.mesh_id, p.prim_id): p.pos + np.eye(3, dtype="f4")[k] for p in ps}
            columns.append(positions(low, t, x) - rest)
        affine.append(np.stack([*columns, rest], axis=2))
        hi = positions(sc, t)
        target.append(np.einsum("ijk,ij->ik", hi[data["hi"]], data["hb"]))
    return np.stack(affine).astype("f4"), np.stack(target).astype("f4")
