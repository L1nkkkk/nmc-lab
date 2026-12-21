from eval10 import *
from probes import store


def run():
    dr = Draw(192)
    traj = []
    lod = []
    pairs = []
    for n in ["plate", "rock", "leather", "wall", "wave", "Corset", "foil", "BoomBox"]:
        v, fs, m, e = dataset(n)
        f = fs[-1]
        dr.frame(v)
        cam = [
            view(n, yaw, 13, (-0.6, 0.42, 0.77), scale)
            for yaw, scale in zip(
                np.linspace(-43, 65, 15),
                np.r_[np.linspace(0.25, 1, 9), np.linspace(1, 0.35, 6)],
            )
        ]
        lev = [0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 0, 0]
        ref = draw(dr, (v, f, m, e), cam)
        tags = ["T", "D", "DS", "L", "F", "FS", "I"]
        if n in ["rock", "plate"]:
            tags += ["A", "B", "C", "E", "AS"]
        if n in ["Corset", "foil"]:
            tags += ["DPX", "BP"]
        for tag in tags:
            name = f"{n}-{tag}-1-17"
            q = dict(np.load("models/" + name + ".npz"))
            trajerr = None
            for l in range(3):
                obj = model(q, l)
                if l == 0:
                    objs = []
                objs.append(obj)
                w, g, _, _ = obj
                r = geometry(v, f, w, g, set(), False)
                r.update(file=name, asset=n, level=l, method=tag)
                if l != 2:
                    r.update(self_pairs=len(intersect(w, g)))
                lod.append(r)
            for i, (c, l, a) in enumerate(zip(cam, lev, ref)):
                img = draw(dr, objs[l], [c])[0]
                err = img[:, :, :3].astype("f") - a[:, :, :3]
                mask = (img[:, :, 3] > 0) | (a[:, :, 3] > 0)
                r = dict(
                    asset=n, file=name, method=tag, frame=i, level=l, **metrics(a, img)
                )
                if i:
                    both = mask | last
                    delta = np.abs(err - trajerr)[both]
                    r.update(delta95=np.percentile(delta, 95), delta_mean=delta.mean())
                    if lev[i - 1] != l:
                        old = draw(dr, objs[lev[i - 1]], [c])[0]
                        r.update(
                            jump_db=metrics(old, img)["db"],
                            jump_iou=metrics(old, img)["iou"],
                        )
                trajerr = err
                last = mask
                traj.append(r)
            # Full vs physically truncated geometry was verified independently.
            if tag in ["D", "DS", "L"]:
                b = Path("streams/" + name + ".s10").read_bytes()
                _, p, d, ends = parse(b)
                for l, size in enumerate(ends):
                    idx = groups(d, p, l)
                    part = b[:size]
                    pairs.append(
                        dict(
                            file=name,
                            level=l,
                            end_B=size,
                            gzip_B=len(gzip.compress(part, 6, mtime=0)),
                            new_vertices=len(idx[-1]),
                            cumulative_vertices=sum(map(len, idx)),
                            stored_geometry_B=d["geom" + str(l)].nbytes,
                            stored_material_B=d["mat" + str(l)].nbytes,
                            byte_exact=(
                                part
                                == Path("streams/" + name + ".p" + str(l)).read_bytes()
                                if l < 2
                                else True
                            ),
                        )
                    )
        print(n, flush=True)
    store("motion", traj)
    store("lod", lod)
    store("prefix", pairs)


if __name__ == "__main__":
    run()
