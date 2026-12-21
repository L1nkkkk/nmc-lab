"""Decode without a reference mesh, optimization framework or external weights."""

from format10 import *
import argparse, sys, csv, hashlib


def glb(path, obj):
    v, f, m, e = obj
    data = bytearray()
    views = []
    acc = []
    images = []

    def add(b):
        i = len(views)
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(b)))
        data.extend(b)
        data.extend(b"\0" * (-len(data) % 4))
        return i

    for a, k in zip(
        [
            v[:, :3],
            v[:, 3:6],
            v[:, 6:10],
            v[:, 10:12],
            v[:, 12:],
            f.ravel().astype("<u2"),
        ],
        ["VEC3", "VEC3", "VEC4", "VEC2", "VEC3", "SCALAR"],
    ):
        x = dict(
            bufferView=add(a.tobytes()),
            componentType=5123 if k == "SCALAR" else 5126,
            type=k,
            count=len(a),
        )
        if not acc:
            x.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        acc.append(x)
    xy = m[:, :, 4:6].astype("f") / 127.5 - 1
    nz = np.sqrt(np.maximum(0, 1 - (xy * xy).sum(2)))
    for img in [
        m[:, :, :3],
        m[:, :, [3, 6, 7]],
        np.dstack([m[:, :, 4:6], u8(nz * 0.5 + 0.5)]),
        e,
    ]:
        if img is None:
            continue
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        images.append(dict(bufferView=add(buf.getvalue()), mimeType="image/png"))
    mat = dict(
        doubleSided=True,
        pbrMetallicRoughness=dict(
            baseColorTexture={"index": 0}, metallicRoughnessTexture={"index": 1}
        ),
        occlusionTexture={"index": 1},
        normalTexture={"index": 2},
    )
    if e is not None:
        mat.update(emissiveTexture={"index": 3}, emissiveFactor=[1, 1, 1])
    a = dict(
        asset=dict(version="2.0", generator="NSC10"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0)],
        meshes=[
            dict(
                primitives=[
                    dict(
                        attributes=dict(
                            POSITION=0, NORMAL=1, TANGENT=2, TEXCOORD_0=3, COLOR_0=4
                        ),
                        indices=5,
                        material=0,
                    )
                ]
            )
        ],
        buffers=[dict(byteLength=len(data))],
        bufferViews=views,
        accessors=acc,
        materials=[mat],
        images=images,
        samplers=[dict(wrapS=33071, wrapT=33071)],
        textures=[dict(source=i, sampler=0) for i in range(len(images))],
    )
    j = json.dumps(a, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(j) + len(data), len(j), b"JSON")
        + j
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


def batch(files, reps, save=True):
    for pp in files:
        name = pp.stem
        t = time.perf_counter_ns()
        b = pp.read_bytes()
        readms = (time.perf_counter_ns() - t) / 1e6
        t = time.perf_counter_ns()
        obj = decode(b)
        cold = (time.perf_counter_ns() - t) / 1e6
        tag, p, d, ends = parse(b)
        assert (
            np.isfinite(obj[0]).all()
            and obj[1].max() < len(obj[0])
            and len(obj[0]) < 65536
        )
        v, f, m, e = obj
        out = dict(v=v, f=f, m=m, e=e if e is not None else np.empty(0, "u1"))
        if tag[0] in "ABCDEF" and tag != "EQ":
            off = decode(b, True)
            assert np.array_equal(m, off[2]) and np.array_equal(f, off[1])
            out["off"] = off[0][:, :3]
        for l in [0, 1]:
            if tag in ["D", "DS", "L"]:
                # Physically cut the file, reopen it and use the same public decoder.
                cut = Path("in") / (name + ".p" + str(l))
                cut.write_bytes(b[: ends[l]])
                vb, ib, mb, _ = decode(cut.read_bytes())
                assert len(ib) < len(f)
                x = decode(b, level=l)
                assert np.array_equal(vb, x[0]) and np.array_equal(ib, x[1])
            else:
                vb, ib, mb, _ = decode(b, level=l)
            out["v" + str(l)] = vb
            out["f" + str(l)] = ib
            if not np.array_equal(mb, m):
                out["m" + str(l)] = mb
        if save:
            np.savez("out/" + name + ".npz", **out)
            if not name.endswith("-43"):
                glb(Path("out/" + name + ".glb"), obj)
        z = gzip.compress(b, 6, mtime=0)
        assert gzip.decompress(z) == b
        ts = []
        for i in range(reps):
            t = time.perf_counter_ns()
            decode(b)
            ts.append((time.perf_counter_ns() - t) / 1e6)
        print(
            json.dumps(
                dict(
                    name=name,
                    sha=hashlib.sha256(b).hexdigest(),
                    size=len(b),
                    gz=len(z),
                    read_ms=readms,
                    first=cold,
                    warm=ts,
                    ends=ends if tag in ["D", "L"] else [],
                    items={k: a.nbytes for k, a in d.items()},
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("file", nargs="?")
    arg.add_argument("--out", default="result.glb")
    arg.add_argument("--off", action="store_true")
    arg.add_argument("--level", type=int, default=2)
    arg.add_argument("--reps", type=int, default=5)
    a = arg.parse_args()
    if a.file:
        glb(Path(a.out), decode(Path(a.file).read_bytes(), a.off, a.level))
    else:
        batch(sorted(Path("in").glob("*.s10")), a.reps)
