"""Uncompressed substitutions are diagnostics. Only intact streams get a byte count."""

from experiment import BASE
from format10 import *
from draw import *
from scipy.ndimage import distance_transform_edt
import csv, sys
from pathlib import Path


def report(name, rows):
    with Path("res/" + name + ".csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def gz(b):
    return len(gzip.compress(b, 6, mtime=0))


def get(n, tag, r, seed=17):
    return Path(f"files/{n}-{tag}-{r}-{seed}.s10").read_bytes()


def pad(mat, holes):
    p = mat.copy()
    if np.any(holes):
        rc = distance_transform_edt(holes, return_distances=False, return_indices=True)
        p[holes] = mat[tuple(rc[:, holes])]
    return p


def main():
    dr = Draw(BASE["render_size"])
    print(dr.ctx.info["GL_RENDERER"])
    out = []
    detail = []
    window = [(-61, 23), (46, -21)]
    for n in sys.argv[1:] or [
        "rock",
        "plate",
        "wall",
        "leather",
        "wave",
        "foil",
        "BoomBox",
        "Corset",
    ]:
        v, gs, m, e = dataset(n)
        f = gs[-1]
        dr.frame(v)
        cam = cams(n) + [
            view(n, x, y, L) for x, y in window for L in [(-0.8, 0.3, 0.3), (0.33, 0.68, 1.0)]
        ]

        def images(data):
            x, g, y, h = data
            dr.setdata(
                (
                    np.ascontiguousarray(x, "f"),
                    np.ascontiguousarray(g, "u4"),
                    mips(y),
                    mips(rgbaxyz(h)) if h is not None else [],
                )
            )
            return [dr.render(c) for c in cam]

        ref = (v, f, m, e)
        orig = images(ref)

        def test(name, model, b=None, holes=None):
            imgs = images(model)
            z = [metrics(i, j) for i, j in zip(orig, imgs)]
            dist = (
                np.linalg.norm(v[:, :3] - model[0][:, :3], axis=1)
                * 1e6
                / np.linalg.norm(np.ptp(v[:, :3], axis=0))
            )
            row = dict(
                asset=n,
                case=name,
                gzip_B=gz(b) if b else "",
                no_uv_hit=holes.mean() if holes is not None else "",
                pos_rms_ppm=np.sqrt(np.mean(dist**2)),
                pos_p99_ppm=np.percentile(dist, 99),
            )
            for key, s in [("dev", z[:6]), ("held", z[6:])]:
                row[key + "_db"] = np.mean([x["db"] for x in s])
                row[key + "_worst"] = min(x["db"] for x in s)
                row[key + "_tile"] = min(x["worst_tile"] for x in s)
                row[key + "_iou"] = min(x["iou"] for x in s)
            out.append(row)
            for i, x in enumerate(z):
                detail.append(
                    dict(asset=n, case=name, view=i, split="dev" if i < 6 else "held", **x)
                )
            if n == "rock":
                print(
                    name,
                    row["gzip_B"],
                    round(row["dev_db"], 4),
                    round(row["held_db"], 4),
                    round(row["pos_p99_ppm"], 3),
                    round(row["held_tile"], 2),
                    flush=True,
                )

        def mix(g, t):
            return (g[0], g[1], t[2], t[3])

        # The original shader treats emissive separately. Its source follows the texture branch.
        def extend(g):
            x, ff, mm, ee = g
            holes = atlas(x, ff, np.zeros((len(x), 8), "f"), len(mm))[1] == 0
            return (x, ff, pad(mm, holes), ee), holes

        if not sheet(n):
            cols = sample(m.astype("f") / 255, v[:, 10:12])
            val, hits = atlas(v, f, cols, len(m))
            test("PBR_vertex", (v, f, u8(val), e), holes=hits == 0)
            test("PBR_vertex_pad", (v, f, pad(u8(val), hits == 0), e), holes=hits == 0)
        for ttag in ["Tx5x4", "Tx6x4", "Tx10x6"] if n == "rock" else ["Tx5x4"]:
            tb = get(n, ttag, 2)
            T = decode(tb)
            test(ttag, T, tb)
            for seed in (17, 43):
                dtag = "D" + str(seed)
                db = get(n, "D", 1, seed)
                D = decode(db)
                if ttag == "Tx5x4":
                    test(dtag, D, db)
                    off = decode(db, off=True)
                    test(dtag + "_off", off)
                    test(dtag + "_refMap", mix(D, ref))
                    if not sheet(n):
                        g, holes = extend(D)
                        test(dtag + "_pad", g, holes=holes)
                    if n == "rock":
                        for choice in ["DS", "L"]:
                            if choice == "L" and seed != 17:
                                continue
                            b = get(n, choice, 1, seed)
                            test(choice + str(seed), decode(b), b)
                test(dtag + "_" + ttag, mix(D, T))
                if ttag == "Tx5x4":
                    test(ttag + "_" + dtag, mix(T, D))
                    for l, h, label in [
                        (0, 4, "colorAO"),
                        (4, 6, "normalXY"),
                        (6, 8, "roughMetal"),
                        (4, 8, "detail"),
                    ]:
                        mm = D[2].copy()
                        mm[:, :, l:h] = T[2][:, :, l:h]
                        test(dtag + "_swap_" + label, (D[0], D[1], mm, D[3]))
        report("cross", out)
        report("cross_views", detail)


if __name__ == "__main__":
    main()
