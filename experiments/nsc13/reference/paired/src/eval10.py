from draw import *
from format10 import *
import igl.copyleft.cgal as cg
import sys, hashlib
from decode import glb


def ctri(f):
    y = np.take_along_axis(f, (f.argmin(1)[:, None] + np.arange(3)) % 3, axis=1)
    return y[np.lexsort(y.T)]


def di(v):
    return np.linalg.norm(np.ptp(v[:, :3], axis=0))


def intersect(v, f):
    a, idx = np.unique(v[:, :3], axis=0, return_inverse=True)
    ff = idx.ravel()[f].astype("int64")
    _, ar = normals(a, ff)
    ok = ar > 0
    ids = np.flatnonzero(ok)
    pairs = cg.remesh_self_intersections(a.astype("d"), ff[ok], detect_only=True)[2]
    return set(tuple(r) for r in np.sort(ids[pairs], axis=1))


def geometry(v, f, w, g, ref, near=True):
    D = di(v)
    bb, non = edges(w, g)
    _, ar = normals(w, g)
    r = dict(N=len(w), faces=len(g), border=bb, nonman=non, deg=(ar == 0).sum())
    if near:
        g = ctri(g)
        f = ctri(f)
        if not np.array_equal(f, g):
            raise ValueError("topology")
        a, b = normals(v, f)
        c, d = normals(w, g)
        ang = np.degrees(np.arccos((a * c).sum(1).clip(-1, 1)))
        ok = b > 0
        vv, first, inv = np.unique(
            v[:, :3], axis=0, return_index=True, return_inverse=True
        )
        cracks = np.linalg.norm(w[:, :3] - w[first[inv.ravel()], :3], axis=1)
        intr = intersect(w, g)
        err = np.linalg.norm(v[:, :3] - w[:, :3], axis=1) * 1e6 / D
        r.update(
            rms=np.mean(err**2) ** 0.5,
            p95=np.percentile(err, 95),
            p99=np.percentile(err, 99),
            max_ppm=err.max(),
            angle=np.average(ang, weights=b),
            angle95=np.percentile(ang[ok], 95),
            flips=np.sum(ok & (ang > 90)),
            newdeg=np.sum(ok & (d == 0)),
            splits=(cracks > 0).sum(),
            gap=cracks.max() / D * 1e6,
            self_pairs=len(intr),
            new_pairs=len(intr - ref),
            idx_ok=True,
            uv_max=abs(v[:, 10:12] - w[:, 10:12]).max(),
            color_max=abs(v[:, 12:] - w[:, 12:]).max(),
            frame_max=abs(v[:, 3:10] - w[:, 3:10]).max(),
        )
    dist, angle = distances(v[:, :3], f, w[:, :3], g)
    r.update(
        surface95=np.percentile(dist, 95) / D * 1e6,
        surface99=np.percentile(dist, 99) / D * 1e6,
        surface_max=np.max(dist) / D * 1e6,
        nearest_ang95=np.percentile(angle, 95),
    )
    return r


def upload(dr, obj):
    v, f, m, e = obj
    dr.setdata(
        (
            np.ascontiguousarray(v, "f"),
            np.ascontiguousarray(f, "u4"),
            mips(m),
            mips(rgbaxyz(e)) if e is not None else [],
        )
    )


def draw(dr, data, cam):
    upload(dr, data)
    return [dr.render(c) for c in cam]


def extra(n):
    return [
        view(n, x, y, L)
        for x, y in [(-61, 23), (46, -21)]
        for L in [(-0.8, 0.3, 0.3), (0.33, 0.68, 1.0)]
    ]


def model(q, l):
    k = str(l) if l != 2 else ""
    return (
        q["v" + k],
        q["f" + k],
        q.get("m" + k, q["m"]),
        q["e"] if q["e"].size else None,
    )


def makebase(n, dr):
    v, gs, m, e = dataset(n)
    f = gs[-1]
    dr.frame(v)
    cam = cams(n) + extra(n)
    refs = draw(dr, (v, f, m, e), cam)
    mask = (
        np.ones(m.shape[:2], bool)
        if sheet(n)
        else atlas(v, f, np.ones((len(v), 8), "f"), 128)[1] > 0
    )
    ref = intersect(v, ctri(f))
    bb, nn = edges(v, f)
    glb(Path("models/" + n + "-ref.glb"), (v, f, m, e))
    return (v, gs, m, e, mask, cam, refs, ref, bb, nn)


def assess(file, dr, base):
    name = file.stem
    n, alg, r, s = name.split("-")
    dev = n in ["plate", "rock"]
    v, gs, m, e, mask, cam, refs, ref, bb, nn = base
    f = gs[-1]
    dr.frame(v)
    q = dict(np.load(file))
    w, g, t, em = model(q, 2)
    d = geometry(v, f, w, g, ref)
    results = draw(dr, (w, g, t, em), cam)
    views = [metrics(x, y) for x, y in zip(refs, results)]
    for row, x, y in zip(views, refs, results):
        z = (
            x[:, :, :3].mean(2)
            > np.percentile(x[x[:, :, 3] > 0, :3].mean(1), 90) - 0.01
        ) & (x[:, :, 3] > 0)
        row["highlight_db"] = ps((x[:, :, :3].astype("f") - y[:, :, :3])[z] / 255)

    def summary(rows, prefix):
        return {
            prefix + "db": np.mean([z["db"] for z in rows]),
            prefix + "worst": min(z["db"] for z in rows),
            prefix + "iou": min(z["iou"] for z in rows),
            prefix + "tile": min(z["worst_tile"] for z in rows),
        }

    d.update(summary(views[:6], ""))
    d.update(summary(views[6:], "unseen_"))
    d.update(matmetrics(m, t, mask))
    d.update(src_nonman=nn, src_border=bb, src_pairs=len(ref))
    if "off" in q:
        off = w.copy()
        off[:, :3] = q["off"]
        diff = np.linalg.norm(w[:, :3] - off[:, :3], axis=1) * 1e6 / di(v)
        err = np.linalg.norm(v[:, :3] - off[:, :3], axis=1) * 1e6 / di(v)
        offim = draw(dr, (off, g, t, em), cam[:6])
        od = [metrics(x, y) for x, y in zip(refs, offim)]
        d.update(
            changed=int((diff > 0).sum()),
            off_delta=np.mean(diff**2) ** 0.5,
            off_rms=np.mean(err**2) ** 0.5,
            off_p99=np.percentile(err, 99),
            **summary(od, "off_")
        )
        for i, row in enumerate(od):
            views[i]["disabled_db"] = row["db"]
    log = json.load(open("raw/logs/" + name + ".json"))
    raw = Path("streams/" + name + ".s10").read_bytes()
    assert log["sha"] == hashlib.sha256(raw).hexdigest()
    tag, p, arr, ends = parse(raw)
    inv = [dict(key=k, B=sz) for k, sz in log["items"].items()]
    inv.append(dict(key="header", B=len(raw) - sum(x["B"] for x in inv)))
    tx = sum((len(t) // (2**i)) ** 2 * 8 for i in range(int(np.log2(len(t))) + 1))
    glow = sum(alen(128 >> i, 6) for i in range(8)) if em is not None else 0
    if "detail" in arr:
        tx = sum(
            alen(len(t) >> i, int(arr["foot"][0])) + 4 * (len(t) >> i) ** 2
            for i in range(int(np.log2(len(t))) + 1)
        )
    elif tag in ["Q", "T"]:
        tx = sum(
            alen(len(t) >> i, int(foot))
            for i in range(int(np.log2(len(t))) + 1)
            for foot in arr["astc"][:2]
        )
    ib = sum(x.size * 2 for x in gs)
    dst = len(v) * 32 + ib + tx + glow
    scratch = (
        len(raw) + len(v) * (11 * 4 + 32 * 4) if tag not in ["T", "Q"] else len(raw)
    )
    d.update(
        asset=n,
        method=alg,
        rate=int(r),
        seed=int(s),
        file=name,
        raw=len(raw),
        gzip=log["gz"],
        first_ms=log["first"],
        cpu50=np.median(log["warm"]),
        cpu95=np.percentile(log["warm"], 95),
        resident_est=dst,
        peak_est=dst + scratch,
        output_B=dst,
        ib_B=ib,
        tex_est=tx,
        planned_B=(
            [12, 20, 32][int(r)] * 1024 if p else [20, 26, 34][int(r)] * len(v) + 16384
        ),
        prefix0=log["ends"][0] if log["ends"] else None,
        prefix1=log["ends"][1] if log["ends"] else None,
    )
    d["geom_ok"] = bool(
        d["p99"] <= 100
        and d["angle"] <= 2
        and d["nonman"] <= nn
        and d["border"] == bb
        and d["flips"] == 0
        and d["new_pairs"] == 0
        and d["newdeg"] == 0
        and d["splits"] == 0
    )
    d["passed"] = bool(
        d["geom_ok"]
        and d["n_p95"] <= 12
        and d["iou"] >= 0.99
        and d["worst"] >= 28
        and d["db"] >= 32
    )
    d["held_ok"] = bool(
        d["geom_ok"]
        and d["n_p95"] <= 12
        and d["unseen_iou"] >= 0.99
        and d["unseen_worst"] >= 28
        and d["unseen_db"] >= 32
    )
    return dict(stats=d, views=views, bytes=inv)


def main():
    out = Path("raw/eval")
    out.mkdir(exist_ok=True)
    dr = Draw(192)
    cache = {}
    for file in sorted(Path("models").glob("*.npz")):
        dest = out / (file.stem + ".json")
        if dest.exists() and dest.stat().st_mtime >= file.stat().st_mtime:
            continue
        n = file.stem.split("-")[0]
        if n not in cache:
            cache[n] = makebase(n, dr)
        r = assess(file, dr, cache[n])
        dest.write_text(json.dumps(r, default=lambda x: x.item()))
        d = r["stats"]
        print(
            file.stem,
            *[
                round(d[k], 3)
                for k in ["gzip", "rms", "p99", "angle", "n_p95", "db", "worst", "iou"]
            ],
            d["passed"],
            flush=True
        )


if __name__ == "__main__":
    main()
