"""C: evaluate intermediate patch points using only shared control features and decoded anchors."""

from format10 import *
from decode import glb


def mids(b, stitch=False):
    tag, p, d, _ = parse(b)
    assert tag == "C"
    v, fs = anchor(d, p)
    f = fs[-1]
    w, _, _, _ = decode(b)
    if p:
        n = 127
        z = bil(d["base"].astype("f")[..., None], lattice(n)).ravel()
        v, f, _ = grid(z, n)
        v = colors(v, None)
        # Evaluate using the 64x64 training chart, including half samples.
        v[:, 10:12] = (lattice(n)[:, ::-1] * 63 + 0.5) / 64
        y = dq(M(patchx(v, p, d["ctrl"].astype("f") / 64), d, "h"), d["scale"])
        v[:, 2] += y[:, 0]
        m = u8(y[:, 1:].reshape(n, n, 8))
        ctrl = v.reshape(n, n, -1)
        rows = ctrl[:, ::4, :3]
        # At a mixed edge, only the coarse endpoints coincide.
        pred = (rows[::2][1:] + rows[::2][:-1]) * 0.5
        delta = rows[1::2] - pred
        if stitch:
            rows[1::2] = pred
            delta = rows[1::2] - pred
        return (v, f, m, None), delta.reshape(-1, 3)
    pairs = np.sort(np.stack([f, f[:, [1, 2, 0]]], 2), axis=2)
    edges, idx, c = np.unique(
        pairs.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True
    )
    ctrl = d["ctrl"].astype("f") / 64
    sv = v[edges].mean(1)
    z = ctrl[edges].mean(1)
    y = dq(M(patchx(sv, p, z), d, "h"), d["scale"])
    sv[:, :3] += y[:, :3]
    mid = w[edges, :3].mean(1)
    delta = (sv[:, :3] - mid)[c == 2]
    if stitch:
        sv[:, :3] = mid
        delta = (sv[:, :3] - mid)[c == 2]
    sv[:, 3:6] = norm(sv[:, 3:6])
    sv[:, 6:9] = norm(sv[:, 6:9])
    sv[:, 9] = np.where(sv[:, 9] >= 0, 1, -1)
    vv = np.vstack([w, sv])
    a, b, c = f.T
    i, j, k = idx.reshape(-1, 3).T + len(v)
    ff = np.vstack(
        [np.c_[a, i, k], np.c_[i, b, j], np.c_[k, j, c], np.c_[i, j, k]]
    ).astype("u4")
    mat = np.vstack([infer(tag, d, v, p)[:, 3:], y[:, 3:]])
    return (vv, ff, u8(atlas(vv, ff, mat, 128)[0]), None), delta


if __name__ == "__main__":
    import sys

    b = Path(sys.argv[1]).read_bytes()
    glb(Path(sys.argv[2]), mids(b, "--snap" in sys.argv)[0])
