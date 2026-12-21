from eval10 import *
from refine import mids
from cluster import partial
import pandas as pd


def store(key, rows):
    pd.DataFrame(rows).to_csv("raw/" + key + ".csv", index=False)


def raw(n, tag, r=1):
    return Path(f"streams/{n}-{tag}-{r}-17.s10").read_bytes()


def probes():
    collision = []
    cont = []
    projection = []
    money = []
    transport = []
    control = []
    meas = []
    xtra = []
    deep = []
    dr = Draw(192)
    for n in ["rock", "plate", "foil", "Corset"]:
        v, gs, im, em = dataset(n)
        f = gs[-1]
        P = sheet(n)
        dr.frame(v)
        cams0 = cams(n)
        ref = draw(dr, (v, f, im, em), cams0)
        D = di(v)
        for tag in ["A", "AF", "AS", "F", "FS", "D", "DS"]:
            b = raw(n, tag)
            _, p, d, ends = parse(b)
            w, g, m, e = decode(b)
            if tag == "A":
                joint = w.copy()
            if tag == "AF":
                frozen = w.copy()
            if tag == "AS":
                assert np.array_equal(frozen, w)
            stats = dict(
                asset=n,
                method=tag,
                size=len(b),
                gz=len(gzip.compress(b, 6, mtime=0)),
                ref_ppm=np.linalg.norm(v[:, :3] - w[:, :3], axis=1).max() / D * 1e6,
            )
            if tag == "AF":
                gap = np.linalg.norm(joint[:, :3] - w[:, :3], axis=1)
                stats.update(
                    joint_shift_rms=np.mean(gap**2) ** 0.5 / D * 1e6,
                    worse_fraction=(
                        np.linalg.norm(joint[:, :3] - v[:, :3], axis=1)
                        > np.linalg.norm(w[:, :3] - v[:, :3], axis=1)
                    ).mean(),
                )
            if tag == "F":
                a, fs = anchor(d, p)
                r = rvq(d, len(a))
                k = r.shape[1] - 8
                bare = dq(r, d["scale"])[:, :k] + a[:, 3 - k : 3]
                stats.update(
                    mlp_delta_ppm=np.sqrt(((bare - w[:, 3 - k : 3]) ** 2).sum(1).mean())
                    / D
                    * 1e6
                )
            control.append(stats)
        if not P:
            cols = sample(im.astype("f") / 255, v[:, 10:12])
            out, hits = atlas(v, f, cols, len(im))
            pred = draw(dr, (v, f, u8(out), em), cams0)
            projection.append(
                dict(
                    asset=n,
                    name="vertex_PBR_only",
                    db=np.mean([metrics(a, b)["db"] for a, b in zip(ref, pred)]),
                    fraction_no_coverage=(hits == 0).mean(),
                    overlap=(hits > 1).mean(),
                )
            )
        if n in ["plate", "rock"]:
            u, h, mat, ee = dataset(n, True)
            rs = draw(dr, (u, h[-1], mat, ee), cams0)
            dist, _ = distances(u[:, :3], h[-1], v[:, :3], f)
            projection.append(
                dict(
                    asset=n,
                    name="full_to_standard",
                    db=np.mean([metrics(a, b)["db"] for a, b in zip(rs, ref)]),
                    iou=min(metrics(a, b)["iou"] for a, b in zip(rs, ref)),
                    surface99=np.percentile(dist, 99) / D * 1e6,
                )
            )
            for method in ["T", "A", "B", "C", "D", "E", "F"]:
                z = decode(raw(n, method))
                renders = draw(dr, z, cams0)
                projection.append(
                    dict(
                        asset=n,
                        name="full_to_" + method,
                        db=np.mean([metrics(a, b)["db"] for a, b in zip(rs, renders)]),
                        iou=min(metrics(a, b)["iou"] for a, b in zip(rs, renders)),
                    )
                )
        if not P:
            for k in [6, 8, 9, 10, 12, 14, 16]:
                q, s = quant(v[:, :3], k)
                x, ii, ic = np.unique(
                    q, axis=0, return_inverse=True, return_counts=True
                )
                ii = ii.ravel()
                allxyz = len(np.unique(v[:, :3], axis=0))
                means = np.array([np.bincount(ii, a) / ic for a in v[:, :3].T]).T
                bad = (np.diff(np.sort(ii[f], axis=1), axis=1) == 0).any(1)
                collision.append(
                    dict(
                        asset=n,
                        bits=k,
                        merged_positions=allxyz - len(x),
                        duplicate_vertex_ids=len(v) - len(x),
                        query_floor_ppm=np.sqrt(
                            ((means[ii] - v[:, :3]) ** 2).sum(1).mean()
                        )
                        / D
                        * 1e6,
                        collapsed_faces=bad.sum(),
                        raw_anchor_payload=(len(v) * 3 * k + 7) // 8,
                    )
                )
        b = raw(n, "C")
        for snap in [False, True]:
            mesh, delta = mids(b, snap)
            dd = np.linalg.norm(delta, axis=1) / D * 1e6
            ds, _ = distances(v[:, :3], f, mesh[0][:, :3], mesh[1])
            cont.append(
                dict(
                    asset=n,
                    snap=snap,
                    nverts=len(mesh[0]),
                    faces=len(mesh[1]),
                    mixed_max_ppm=dd.max(),
                    mixed_p95_ppm=np.percentile(dd, 95),
                    mixed_changed=(dd > 0.01).sum(),
                    same_density_representatives=len(dd),
                    dist99=np.percentile(ds, 99) * 1e6 / D,
                    nonman=edges(mesh[0], mesh[1])[1],
                )
            )
            if not snap and n in ["plate", "rock"]:
                glb(Path("models/" + n + "-C-x2.glb"), mesh)
        if n in ["rock", "plate"]:
            for tag in ["E", "EQ"]:
                b = raw(n, tag)
                _, p, d, _ = parse(b)
                pages = [read(d["pages"], int(i))[0] for i in d["offset"][:-1]]
                tot = lambda k: sum(z[k].nbytes for z in pages)
                money.append(
                    dict(
                        asset=n,
                        tag=tag,
                        clusters=len(pages),
                        nverts=len(v),
                        local_copies=sum(len(z["ids"]) for z in pages),
                        duplicate_ratio=sum(len(z["ids"]) for z in pages) / len(v) - 1,
                        pin_and_mask=tot("pin") + tot("edge") + tot("border"),
                        ids=tot("ids"),
                        local_tri=tot("tri"),
                        offset=d["offset"].nbytes,
                        pages=d["pages"].nbytes,
                        global_B=len(b) - d["pages"].nbytes,
                        bytes=len(b),
                    )
                )
                rand = np.random.default_rng(17)
                idx = rand.permutation(len(pages))
                x0 = idx[: max(2, len(pages) // 10)]
                x1 = idx[len(x0) : 2 * len(x0)]
                with open(f"streams/{n}-{tag}-1-17.s10", "rb", buffering=0) as fp:
                    for rep in range(21):
                        meta = None
                        for state, i in [("first", idx[rep]), ("next", idx[-rep - 1])]:
                            st = time.perf_counter_ns()
                            obj, meta, cost = partial(fp, int(i), meta)
                            ms = (time.perf_counter_ns() - st) / 1e6
                            meas.append(
                                dict(
                                    asset=n,
                                    mode=tag,
                                    rep=rep,
                                    state=state,
                                    page=i,
                                    B=cost,
                                    vertices=len(obj[0]),
                                    cpu_ms=ms,
                                )
                            )
                    cached = {}
                    meta = None
                    for phase, ids in [("cold", x0), ("repeat", x0), ("cut", x1)]:
                        st = time.perf_counter_ns()
                        cost = miss = 0
                        for j in ids:
                            if j not in cached:
                                cached[j], meta, readB = partial(fp, int(j), meta)
                                cost += readB
                                miss += 1
                        transport.append(
                            dict(
                                asset=n,
                                mode=tag,
                                state=phase,
                                count=len(ids),
                                miss=miss,
                                B=cost,
                                cpu_ms=(time.perf_counter_ns() - st) / 1e6,
                            )
                        )
        if n in ["foil", "Corset"]:
            for tag in ["B", "BX", "T"]:
                w, g, m, e = decode(raw(n, tag))
                u = ctri(g)
                xtra.append(
                    dict(
                        asset=n,
                        mode=tag,
                        unique=len(np.unique(w[:, :3], axis=0)),
                        source_unique=len(np.unique(v[:, :3], axis=0)),
                        self_count=len(intersect(w, u)),
                        nonman=edges(w, g)[1],
                        pos99=np.percentile(
                            np.linalg.norm(w[:, :3] - v[:, :3], axis=1), 99
                        )
                        / D
                        * 1e6,
                    )
                )
    for key, data in zip(
        [
            "collision",
            "patch",
            "projection",
            "meshlets",
            "cache",
            "conditions",
            "page_time",
            "thin",
        ],
        [collision, cont, projection, money, transport, control, meas, xtra],
    ):
        store(key, data)


if __name__ == "__main__":
    probes()
