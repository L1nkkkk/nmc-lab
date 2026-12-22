"""Pilot: patch newly flipped/collapsed triangles, keeping coincident FP32 copies together."""

import numpy as np
from recheck import A, M, dump, changed_faces
import struct
import zstandard as zstd
from instances import source, transform


def make_fix(v, f):
    q, scale = M.quantize_q16(v)
    out = M.dequantize_q16(q, scale)
    before_flips, before_deg, _ = changed_faces(v, out, f)
    _, inv = np.unique(v, axis=0, return_inverse=True)
    inv = inv.ravel()
    mask = np.zeros(len(v), bool)
    passes = 0
    while True:
        flip, flat, _ = changed_faces(v, out, f)
        bad = flip | flat
        if not bad.any():
            break
        assert passes < 64
        prev = mask.sum()
        mask |= np.isin(inv, np.unique(inv[f[bad].ravel()]))
        assert mask.sum() > prev
        out[mask] = v[mask]
        passes += 1
    idx = np.flatnonzero(mask).astype("<u4")
    raw = (
        np.diff(idx, prepend=np.uint32(0)).astype("<u4").tobytes()
        + v[idx].astype("<f4").tobytes()
    )
    payload = zstd.ZstdCompressor(level=9).compress(raw)
    packet = struct.pack("<4sII", b"F32P", len(idx), len(payload)) + payload
    return (
        out,
        packet,
        dict(
            flip0=int(before_flips.sum()),
            deg0=int(before_deg.sum()),
            fixed_vertices=len(idx),
            passes=passes,
            bytes=len(packet),
        ),
    )


def correct(points, packet):
    tag, n, l = struct.unpack_from("<4sII", packet)
    assert tag == b"F32P" and l == len(packet) - 12
    raw = zstd.ZstdDecompressor().decompress(packet[12:])
    assert len(raw) == n * 16
    idx = np.frombuffer(raw, "<u4", n).cumsum()
    points = points.copy()
    points[idx] = np.frombuffer(raw, "<f4", 3 * n, 4 * n).reshape(n, 3)
    return points


def main():
    from fresh_inputs import load

    res = []
    for name in [
        "Lantern",
        "AntiqueCamera",
        "ABeautifulGame",
        "local_Bishop",
        "BrainStem",
    ]:
        if name == "local_Bishop":
            uniq, inst = source()
            _, v, f = uniq[-1]
            instances = [T for i, b, T in inst if i == len(uniq) - 1]
        else:
            m = load(name) if name == "BrainStem" else A.load_asset(name, offline=True)
            v, f = m.pos, m.faces
            instances = [np.eye(4)]
        out, buf, stats = make_fix(v, f)
        y = correct(M.dequantize_q16(*M.quantize_q16(v)), buf)
        assert np.array_equal(y, out)
        flips = degs = 0
        for T in instances:
            flip, flat, _ = changed_faces(transform(v, T), transform(y, T), f)
            flips += int(flip.sum())
            degs += int(flat.sum())
        res.append(
            dict(
                asset=name,
                **stats,
                world_instances_checked=len(instances),
                world_flips_after=flips,
                world_new_deg_after=degs,
            )
        )
        print(res[-1], flush=True)
        dump("guard", res)


if __name__ == "__main__":
    main()
