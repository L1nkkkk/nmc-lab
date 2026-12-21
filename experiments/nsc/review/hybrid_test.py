"""A separate decoder process, with no torch/model imports."""

from experiment import BASE, passed
from hybrid_decode import unhybrid
from eval10 import *
from cross import report, get
import time

root = sys.argv[1] if len(sys.argv) > 1 else "hybrid"
assert root in ("hybrid", "weld")
dr = Draw(BASE["render_size"])
out = []
details = []
for n in ["rock", "foil", "BoomBox", "Corset"]:
    v, gs, m, e = dataset(n)
    f = gs[-1]
    dr.frame(v)
    cams10 = cams(n) + extra(n)
    ref = draw(dr, (v, f, m, e), cams10)
    mask = atlas(v, f, np.ones((len(v), 8), "f"), 128)[1] > 0
    found = intersect(v, ctri(f))
    bb, nn = edges(v, f)
    rt = get(n, "Tx6x4", 2)
    tt = decode(rt)
    for path in sorted(Path(root).glob(n + "-*.s10")):
        name = path.stem
        _, alg, k, s = name.split("-")
        b = path.read_bytes()
        gz = gzip.compress(b, 6, mtime=0)
        assert gzip.decompress(gz) == b
        tag, p, d, _ = parse(b)
        assert tag == alg and np.array_equal(d["astc"], parse(rt)[2]["astc"])
        w, g, t, em = unhybrid(b)
        assert np.array_equal(t, tt[2]) and np.array_equal(em, tt[3])
        old_diff = None
        if root == "hybrid" and alg in ["HL", "HS"]:
            reference = decode(
                get(n, "L" if alg == "HL" else "DS", [5, 7, 9].index(int(k)), int(s))
            )
            old_diff = np.abs(reference[0] - w).max()
            assert np.array_equal(reference[1], g) and old_diff < 1e-6
        obj = dict(
            asset=n,
            method=alg,
            bits=int(k),
            seed=int(s),
            name=name,
            raw_B=len(b),
            gzip_B=len(gz),
            sha=hashlib.sha256(b).hexdigest(),
            source_vertex_maxabs=old_diff,
        )
        obj.update(geometry(v, f, w, g, found))
        obj.update(matmetrics(m, t, mask))
        res = draw(dr, (w, g, t, em), cams10)
        views = [metrics(x, y) for x, y in zip(ref, res)]
        for i, row in enumerate(views):
            details.append(dict(name=name, view=i, split="dev" if i < 6 else "held", **row))
        for prefix, rows in [("", views[:6]), ("unseen_", views[6:])]:
            obj[prefix + "db"] = np.mean([x["db"] for x in rows])
            obj[prefix + "worst"] = min(x["db"] for x in rows)
            obj[prefix + "tile"] = min(x["worst_tile"] for x in rows)
            obj[prefix + "iou"] = min(x["iou"] for x in rows)
        obj["geom_ok"], dev, held = passed(obj, bb, nn)
        obj["ok"] = dev and held
        out.append(obj)
    print(
        n, "streams", len(out), "passes", sum(x["ok"] for x in out if x["asset"] == n), flush=True
    )
    if out:
        report(root, out)
        report(root + "_views", details)
assert len(out) == (104 if root == "hybrid" else 63)
