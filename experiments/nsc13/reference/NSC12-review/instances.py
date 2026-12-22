"""ABeautifulGame: test retaining instances with independent object-space Q16 per distinct primitive."""

import sys
import numpy as np
import hashlib
from pathlib import Path
from recheck import A, M, N, C, dump, changed_faces
import struct, json
from collections import Counter

H = struct.Struct("<4sII")
INST = struct.Struct("<II16d")


def transform(p, T):
    return (p.astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


def source():
    name = "ABeautifulGame"
    raw = A.fetch_khronos_glb(name, offline=True).read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith("bd7133b4b322aae9")
    jl = struct.unpack_from("<I", raw, 12)[0]
    d = json.loads(raw[20 : 20 + jl])
    buf = raw[28 + jl :]
    uniques = []
    keys = {}
    ids = []
    for i, m in enumerate(d["meshes"]):
        assert len(m["primitives"]) == 1
        prim = m["primitives"][0]
        assert prim.get("mode", 4) == 4 and "targets" not in prim
        attrs = {k: A._read_accessor(d, buf, v) for k, v in prim["attributes"].items()}
        p = attrs["POSITION"]
        f = A._read_accessor(d, buf, prim["indices"]).astype("<u4").reshape(-1, 3)
        # Equality over the full index sequence and all actual input attributes, independent of materials.
        key = (
            f.tobytes(),
            tuple(
                (k, a.dtype.str, a.shape, a.tobytes()) for k, a in sorted(attrs.items())
            ),
        )
        if key not in keys:
            keys[key] = len(uniques)
            uniques.append((m["name"], p, f))
        ids.append((keys[key], prim["material"]))
    inst = []

    def walk(ni, P):
        nd = d["nodes"][ni]
        T = P @ A._mat4_from_trs(nd)
        if "mesh" in nd:
            assert np.linalg.det(T[:3, :3]) > 0
            inst.append((*ids[nd["mesh"]], T))
        for k in nd.get("children", []):
            walk(k, T)

    for i in d["scenes"][d.get("scene", 0)]["nodes"]:
        walk(i, np.eye(4))
    return uniques, inst


def pack(streams, inst):
    return (
        H.pack(b"G12A", len(streams), len(inst))
        + b"".join(INST.pack(a, b, *T.ravel()) for a, b, T in inst)
        + b"".join(struct.pack("<I", len(s)) + s for s in streams)
    )


def reload(mo, buf):
    sig, n, m = H.unpack_from(buf)
    assert sig == b"G12A"
    p = H.size
    inst = []
    parts = []
    for _ in range(m):
        a, b, *t = INST.unpack_from(buf, p)
        p += INST.size
        inst.append((a, b, np.array(t).reshape(4, 4)))
    for _ in range(n):
        (l,) = struct.unpack_from("<I", buf, p)
        p += 4
        q, s, f, _ = C.decode_ns12_stream(mo, buf[p : p + l])
        p += l
        parts.append((q, s, f))
    assert p == len(buf)
    return parts, inst


def expand(parts, inst):
    per = []
    tri = []
    mat = []
    vertex = 0
    for a, b, T in inst:
        q, s, f = parts[a]
        points = transform(M.dequantize_q16(q, s), T)
        per.append(points)
        tri.append(f + vertex)
        vertex += len(points)
        mat.append(np.full(len(f), b))
    return np.vstack(per), np.vstack(tri), np.concatenate(mat)


def main():
    mo = M.MeshOpt(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    uniq, inst = source()
    cnt = Counter(a for a, _, _ in inst)
    base = []
    cand = []
    details = []
    for i, (name, v, f) in enumerate(uniq):
        print("Mesh", name, len(v), cnt[i], flush=True)
        # Test six vertex orders times four outer encodings. Compress the same vertex stream with each outer.
        options = {}
        for order in C.ORDER_NAMES:
            orig = C.encode_ns12_stream(
                mo, v, f, C.CODEC_MESHOPT_V1, order, N.OUTER_NONE
            )
            h, segs = N.parse_ns12(orig)
            start = 8 + struct.unpack_from("<I", segs[N.SEC_POS], 4)[0]
            pos = segs[N.SEC_POS]
            for oc, tag in N.OUTER_NAMES.items():
                secs = {
                    **segs,
                    N.SEC_POS: pos[:start] + N.outer_compress(pos[start:], oc),
                }
                b = N.pack_ns12(
                    len(v),
                    len(f),
                    h["scale"],
                    h["contract"],
                    h["pos_codec"],
                    oc,
                    secs,
                    h["n_pages"],
                    h["page_size"],
                    h["subgroup_size"],
                    h["flags"],
                )
                if oc == N.OUTER_NONE:
                    assert b == orig
                options[order + "_" + tag] = b
        bt = min(options, key=lambda k: len(options[k]))
        base.append(options[bt])
        cand.append(
            C.encode_ns12_stream(mo, v, f, C.CODEC_MPARA_PLANES, "raw", N.OUTER_ZSTD)
        )
        q, s = M.quantize_q16(v)
        flip, flat, _ = changed_faces(v, M.dequantize_q16(q, s), f)
        details.append(
            dict(
                mesh=name,
                vertices=len(v),
                faces=len(f),
                instances=cnt[i],
                best_meshopt=bt,
                mo_B=len(base[-1]),
                b_B=len(cand[-1]),
                saved_B=len(base[-1]) - len(cand[-1]),
                local_flips=int(flip.sum()),
                local_new_deg=int(flat.sum()),
            )
        )
        dump("instance_parts", details)
    m = A.load_asset("ABeautifulGame", offline=True)
    assert np.array_equal(
        np.vstack([transform(uniq[i][1], T) for i, _, T in inst]), m.pos
    )
    outputs = []
    for method, streams in [("meshopt", base), ("pathB", cand)]:
        blob = pack(streams, inst)
        parts, instances = reload(mo, blob)
        for (_, v, f), (q, s, g) in zip(uniq, parts):
            u, t = M.quantize_q16(v)
            assert np.array_equal(q, u) and s.tobytes() == t.tobytes()
            assert np.array_equal(M.canonical_faces(f), M.canonical_faces(g))
        points, faces, mat = expand(parts, instances)
        assert np.array_equal(mat, m.mat_ids)
        assert np.array_equal(M.canonical_faces(m.faces), M.canonical_faces(faces))
        flip, flat, area = changed_faces(m.pos, points, m.faces)
        diag = np.linalg.norm(np.ptp(m.pos, 0))
        error = np.linalg.norm(m.pos - points, axis=1) * 1e6 / diag
        outputs.append(
            dict(
                codec=method,
                meshes=len(uniq),
                instances=len(inst),
                stored_v=sum(len(v) for _, v, _ in uniq),
                stored_f=sum(len(f) for _, _, f in uniq),
                section_B=sum(map(len, streams)),
                directory_instances_B=len(blob) - sum(map(len, streams)),
                total_B=len(blob),
                exact_local_q16=True,
                cyclic_faces=True,
                material_ids=True,
                world_p99_ppm=round(float(np.percentile(error, 99)), 5),
                world_flips=int(flip.sum()),
                world_new_deg=int(flat.sum()),
                world_flip_area_ppm=round(
                    float(area[flip].sum() / area.sum() * 1e6), 6
                ),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
        print(outputs[-1], flush=True)
        dump("instance_totals", outputs)


if __name__ == "__main__":
    main()
