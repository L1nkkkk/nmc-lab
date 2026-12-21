"""Rock and unstructured mesh experiment. Self contained, loads no input assets or NN framework."""

from format10 import *


def mat_at_vertices(m, v, d):
    return (sample(m.astype("f") / 255, v[:, 10:12]) - d["scale"][0, 3:]) / d["scale"][1, 3:]


def predict(y, prev, idx, v, mode, d):
    if not len(prev):
        return np.zeros((len(idx), 3), "f")
    avg, x = context(y, neigh(prev, idx, v, False))
    return avg[:, :3] + (M(x, d, "h") if mode != "HL" else 0)


def layout(x):
    # Global vertex order is the stable tie break inside each coarse cell.
    _, idx, r, c = np.unique(x, axis=0, return_index=True, return_inverse=True, return_counts=True)
    r = r.ravel()
    order = np.argsort(r, kind="stable")
    remaining = order[idx[r[order]] != order]
    start = np.cumsum(c) - c
    width = np.ceil(np.log2(c[r[remaining]])).astype(int)
    return r, order, remaining, start, width, idx[r]


def weld_map(x, flags):
    if flags is None:
        _, j, r = np.unique(x, axis=0, return_index=True, return_inverse=True)
        return j[r.ravel()]
    r, order, rem, start, width, rep = layout(x)
    buf = np.unpackbits(flags, bitorder="little")
    assert len(buf) == (sum(width) + 7) // 8 * 8
    ix = 0
    for q, w in zip(rem, width):
        offset = int(buf[ix : ix + w] @ (1 << np.arange(w)))
        ix += w
        j = order[start[r[q]] + offset]
        assert j <= q and r[j] == r[q]
        rep[q] = j
    return rep


def unhybrid(b):
    tag, p, d, ends = parse(b)
    assert not p and len(ends) == 3
    if tag == "T":
        return decode(b)
    assert tag in ["HL", "HS", "HG", "HJ"]
    v, fs = anchor(d, p)
    m = tex(d["astc"], 128)
    vals = np.zeros((len(v), 3), "f")
    if tag == "HJ":
        vals = np.c_[vals, mat_at_vertices(m, v, d)]
    prev = np.empty(0, "i")
    k = int(d["depth"][0])
    for i, idx in enumerate(groups(d, p)):
        pr = predict(vals, prev, idx, v, tag, d)
        q = unbits(d["geom" + str(i)], k, 3 * len(idx)).reshape(-1, 3)
        vals[idx, :3] = pr + (q - ((1 << (k - 1)) - 1)) * d["sf" + str(i)]
        prev = np.r_[prev, idx]
    coarse = v[:, :3].copy()
    v[:, :3] += dq(vals[:, :3], d["scale"][:, :3])
    v[:, :3] = v[weld_map(coarse, d.get("weld")), :3]
    return v, fs[-1], m, emit(d)


if __name__ == "__main__":
    import sys

    v, f, m, e = unhybrid(Path(sys.argv[1]).read_bytes())
    np.savez(sys.argv[2], v=v, f=f, m=m, e=np.array([]) if e is None else e)
