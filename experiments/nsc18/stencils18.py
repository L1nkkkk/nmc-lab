"""Cage stencils and the four-step NSC18a fit. No residuals."""

from common18 import *
import igl
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from collections import defaultdict


def rings(p, active=None):
    # Group by bit-exact numerical position within ONE primitive, not by UV.
    _, key, n = np.unique(p.pos, axis=0, return_inverse=True, return_counts=True)
    key = key.ravel()
    want = n > 1
    if active is not None:
        keep = np.zeros(len(n), bool)
        keep[key[active]] = True
        want &= keep
    if p.joints is not None:
        attr = np.column_stack([p.joints, p.weights])
        lo = np.full((len(n), attr.shape[1]), np.inf)
        hi = -lo
        np.minimum.at(lo, key, attr)
        np.maximum.at(hi, key, attr)
        want &= (lo == hi).all(1)
    # At a closed manifold vertex the oriented link is a single simple cycle.
    links = defaultdict(list)
    tri = key[p.faces]
    for j in range(3):
        selected = tri[want[tri[:, j]]]
        for x, y, z in np.roll(selected, -j, axis=1).tolist():
            links[x].append((y, z))
    good = np.zeros(len(n), bool)
    for x, arcs in links.items():
        d = dict(arcs)
        if len(arcs) < 3 or len(d) != len(arcs) or set(d) != set(d.values()) or x in d:
            continue
        y = start = arcs[0][0]
        for i in range(len(arcs)):
            y = d[y]
            if y == start:
                break
        good[x] = i + 1 == len(arcs)
    return key, n, good


def prepare(h, p, ix):
    v = h.pos[ix]
    assert np.all(np.abs(v - p.pos) <= (np.ptp(v, axis=0) + 1e-6) * 2 / 65535 + 1e-6)
    k, n, closed = rings(p)
    a, c, ok = rings(h, ix)
    amin = np.full(len(n), len(c), dtype=int)
    amax = np.full(len(n), -1, dtype=int)
    np.minimum.at(amin, k, a[ix])
    np.maximum.at(amax, k, a[ix])
    keep = (amin == amax) & (c[amin] == n) & ok[amin] & closed
    if len(p.faces) < 64:
        keep[:] = False
    _, first = np.unique(k, return_index=True)
    copies = np.flatnonzero(keep[k] & (np.arange(len(k)) != first[k]))
    pairs = np.column_stack((copies, first[k[copies]])).astype("<u4")
    # Freeze ambiguous copies and all open edges. Keep separate render wedges.
    lock = (n[k] > 1) & ~keep[k]
    if len(p.faces) < 64:
        lock[:] = True
    return pairs, lock


def topology(p, pairs):
    # Order is based on stable render indices, not on positions after fitting.
    ids = np.arange(len(p.pos))
    if len(pairs):
        ids[pairs[:, 0]] = pairs[:, 1]
    first, key = np.unique(ids, return_inverse=True)
    key = key.ravel()
    V = p.pos[first].astype("f8")
    assert np.array_equal(V[key], p.pos)
    faces = key[p.faces]
    re = np.stack((p.faces, np.roll(p.faces, -1, 1)), axis=2).reshape(-1, 2)
    re = np.unique(np.sort(re, axis=1), axis=0)
    ge = np.stack((faces, np.roll(faces, -1, 1)), axis=2).reshape(-1, 2)
    edge, inv, counts = np.unique(np.sort(ge, axis=1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    v = len(first)
    emap = np.searchsorted(edge[:, 0] * v + edge[:, 1], np.sort(key[re], axis=1) @ np.array([v, 1]))
    assert np.array_equal(edge[emap], np.sort(key[re], axis=1))
    j = np.arange(len(inv))
    lo = np.full(len(edge), len(inv))
    hi = np.zeros(len(edge), int)
    np.minimum.at(lo, inv, j)
    np.maximum.at(hi, inv, j)
    opp = np.roll(faces, -2, axis=1).ravel()
    two = (counts == 2) & (ge[lo] == ge[hi, ::-1]).all(1) & (opp[lo] != opp[hi])
    return V, first, key, faces, edge, emap, lo, hi, opp, two


class Op:
    def __init__(self, p, pairs, kind, lock=None, stored=None):
        V, first, key, faces, e, emap, lo, hi, opp, two = topology(p, pairs)
        self.V, self.first, self.key, self.kind = V, first, key, kind
        self.faces, self.e, self.emap = faces, e, emap
        n = len(V)
        m = len(e)
        self.child = M.refine(p, 1)[0]
        fixed = np.zeros(n, bool)
        fixed[e[~two].ravel()] = True
        if lock is not None:
            fixed |= lock[first]
        if stored is None:
            fn = M.normalize(E.area_vector((V, faces)))
            smooth = two & ((fn[lo // 3] * fn[hi // 3]).sum(1) >= np.cos(np.deg2rad(35)))
            smooth &= ~fixed[e].any(1)
            self.flags = np.packbits(np.r_[smooth, fixed])
        else:
            bits = np.unpackbits(stored).astype(bool)
            smooth, fixed = bits[:m], bits[m : m + n]
            assert not np.any(smooth & ~two)
        self.fixed = fixed
        # One row for each geometric vertex, then one for each geometric edge.
        R = np.arange(n)
        od = n + np.arange(m)
        val = np.bincount(e.ravel(), minlength=n)
        sharp = np.bincount(e[~smooth].ravel(), minlength=n)
        if kind == "loop":
            reg = (sharp == 0) & (val >= 3) & ~fixed
            crease = (sharp == 2) & ~fixed
            beta = np.zeros(n)
            k = val[reg]
            beta[reg] = (0.625 - (0.375 + 0.25 * np.cos(2 * np.pi / k)) ** 2) / k
            nei = e.ravel()
            adj = e[:, ::-1].ravel()
            weight = beta[nei] + 0.125 * crease[nei] * np.repeat(~smooth, 2)
            diag = 1 - beta * val - 0.25 * crease
            r = np.r_[R, nei, np.repeat(od, 2), od[smooth], od[smooth]]
            c = np.r_[R, adj, e.ravel(), opp[lo[smooth]], opp[hi[smooth]]]
            d = np.r_[
                diag, weight, np.repeat(np.where(smooth, 0.375, 0.5), 2), np.ones(2 * smooth.sum()) * 0.125
            ]
        else:
            r = np.r_[R, np.repeat(od, 2)]
            c = np.r_[R, e.ravel()]
            d = np.r_[np.ones(n), np.full(2 * m, 0.5)]
        self.S = sp.csr_matrix((d, (r, c)), shape=(n + m, n))
        self.S.eliminate_zeros()
        assert np.allclose(self.S.sum(axis=1), 1)
        self.reindex = np.r_[key, n + emap]
        self.smooth = smooth
        if kind == "flat":
            assert np.allclose((self.S @ V)[self.reindex], self.child.pos, rtol=1e-6, atol=1e-6)

    def points(self, x):
        u = self.S @ x
        if self.kind == "pn":
            # Exact midpoint of each cubic PN boundary using cage geometric normals.
            # Keep sharp and open edges straight. No transmitted normals or residuals.
            i, j = self.e[self.smooth].T
            v = x[j] - x[i]
            normals = M.normals(x, self.faces)
            a, b = normals[i], normals[j]
            u[len(x) + np.flatnonzero(self.smooth)] += 0.125 * (
                (v * b).sum(1, keepdims=True) * b - (v * a).sum(1, keepdims=True) * a
            )
        return u

    def output(self, x):
        return M.build(self.child, self.points(x)[self.reindex].astype("f4"))


class Target:
    def __init__(self, h):
        self.x = h.pos.astype("f8")
        self.f = h.faces.astype("i8")
        self.bvh = igl.AABB()
        self.bvh.init(self.x, self.f)

    def nearest(self, q):
        return self.bvh.squared_distance(self.x, self.f, np.ascontiguousarray(q, "f8"))[2]


def fit(op, target):
    # Matched objective on all three methods. No textures, joint data, or evaluation poses here.
    V = op.V
    if np.all(op.fixed):
        return V
    nv = len(V)
    e = op.e
    faces = op.reindex[op.child.faces]
    cent = sp.csr_matrix(
        (np.full(faces.size, 1 / 3), (np.repeat(np.arange(len(faces)), 3), faces.ravel())),
        shape=(len(faces), len(op.S.indptr) - 1),
    )
    A = sp.vstack((op.S, cent @ op.S), format="csr")
    flat = np.vstack([V, V[e].mean(1)])
    start = np.vstack([flat, cent @ flat])
    # Equal contribution within each row type. Centroids provide face-interior supervision.
    wt = np.r_[np.full(nv, 0.65), np.full(len(e), 0.75), np.ones(len(faces))]
    free = np.flatnonzero(~op.fixed)
    B = A[:, free].tocsc()
    Bt = B.T.multiply(wt).tocsr()
    H = Bt @ B + sp.eye(len(free)) * 0.06
    solve = sla.splu(H.tocsc(), permc_spec="MMD_AT_PLUS_A")
    length = np.linalg.norm(V[e[:, 1]] - V[e[:, 0]], axis=1)
    order = np.lexsort((np.repeat(length, 2), e.ravel()))
    cnt = np.bincount(e.ravel(), minlength=nv)
    cap = 0.4 * np.repeat(length, 2)[order[cnt.cumsum() - (cnt + 1) // 2]]
    x = V.copy()
    for i in range(4):
        y = op.points(x)
        z = np.vstack([y, cent @ y])
        # First iteration uses a common flat correspondence (inverse fitting).
        goal = target.nearest(start if not i else z)
        goal[:nv] = V
        # For PN the edge offsets are recomputed on each iteration and frozen within the solve.
        step = solve.solve(Bt @ (goal - z) - 0.06 * (x - V)[free])
        x[free] += 0.9 * step
        diff = x - V
        x = V + diff * np.minimum(1, cap / np.maximum(np.linalg.norm(diff, axis=1), 1e-30))[:, None]
    assert np.isfinite(x).all()
    return x
