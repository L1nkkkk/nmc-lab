"""A diagnostic non-neural control. Index buffer and vertex identity do not change.
Exact repeated Q16 triples share a value only, with every reference paid for.
Usage: python position_dict.py REPO [libmeshoptimizer_path] [--chess]"""

import sys
import numpy as np
import csv
import gc
import hashlib
from pathlib import Path
from recheck import A, M, N, C, OUT, dump
import struct
import tempfile

DICT_ID = 200  # experimental; not a codec in upstream NS12
META = struct.Struct("<B3xIII")


def packdict(q):
    _, I, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    pos = np.sort(I)
    dup = I[inv] != np.arange(len(q))
    last = {}
    delta = []
    for i, k in enumerate(inv):
        if k in last:
            delta.append(i - last[k])
        last[k] = i
    by_first = inv[pos].argsort().astype("<u4")
    mask = N.outer_compress(np.packbits(dup, bitorder="little").tobytes(), N.OUTER_ZSTD)
    idx = N.outer_compress(
        np.array(delta, dtype="<u4").view("u1").reshape(-1, 4).T.tobytes(), N.OUTER_ZSTD
    )
    return q[pos], by_first[inv], mask, idx


def unpackdict(n, mask, idx):
    dup = np.unpackbits(
        np.frombuffer(N.outer_decompress(mask, N.OUTER_ZSTD), "u1"), bitorder="little"
    )[:n].astype(bool)
    rel = (
        np.frombuffer(N.outer_decompress(idx, N.OUTER_ZSTD), "u1")
        .reshape(4, -1)
        .T.copy()
        .view("<u4")
        .ravel()
    )
    assert dup.sum() == len(rel)
    ref = np.empty(n, "<u4")
    ref[~dup] = np.arange(n - len(rel), dtype="<u4")
    for i, d in zip(np.flatnonzero(dup), rel):
        assert 0 < int(d) <= i
        ref[i] = ref[i - int(d)]
    return ref


def context(n, f):
    adj, et = M.build_topology(n, f)
    order = np.arange(n, dtype=np.int32)
    _, p, nb, tri = M.precompute_causal_context(n, f, adj, et, order)
    return order, p, nb, tri


def encode(mo, m, mode):
    q, s = M.quantize_q16(m.pos)
    ib = N.encode_index_section(mo, m.faces, len(q), N.CONTRACT_RENDER_EQUIV)
    f, _ = N.decode_index_section(mo, ib)
    u, ref, mask, idx = packdict(q)
    if mode == 1:
        ctx = context(len(u), ref[f])
        err = np.empty(u.shape, dtype=np.int64)
        for t in range(len(u)):
            err[t] = u[t].astype(np.int64) - C.predict_step(u, t, *ctx)
        raw = C.pack_byte_planes(C.zigzag_encode_u16(err))
    else:
        raw = u.tobytes()
    b = (
        META.pack(mode, len(u), len(mask), len(idx))
        + mask
        + idx
        + N.outer_compress(raw, N.OUTER_ZSTD)
    )
    return N.pack_ns12(
        len(q),
        len(f),
        s,
        N.CONTRACT_RENDER_EQUIV,
        DICT_ID,
        N.OUTER_ZSTD,
        {N.SEC_INDEX: ib, N.SEC_POS: b},
    )


def decode(mo, blob):
    h, sections = N.parse_ns12(blob)
    assert h["pos_codec"] == DICT_ID
    f, _ = N.decode_index_section(mo, sections[N.SEC_INDEX])
    b = sections[N.SEC_POS]
    mode, k, l1, l2 = META.unpack_from(b)
    start = META.size
    ref = unpackdict(
        h["n_verts"], b[start : start + l1], b[start + l1 : start + l1 + l2]
    )
    start += l1 + l2
    raw = N.outer_decompress(b[start:], N.OUTER_ZSTD)
    if mode == 1:
        ctx = context(k, ref[f])
        u = np.zeros((k, 3), dtype="<u2")
        diff = C.zigzag_decode_i64(C.unpack_byte_planes(raw, k))
        for t in range(k):
            u[t] = ((C.predict_step(u, t, *ctx) + diff[t]) & 65535).astype("<u2")
    else:
        u = np.frombuffer(raw, dtype="<u2").reshape(k, 3)
    return u[ref], h["scale"], f, k, start


def main():
    args = [a for a in sys.argv[2:] if a != "--chess"]
    mo = M.MeshOpt(Path(args[0]) if args else None)
    by_name = {
        r["asset"]: r
        for r in csv.DictReader((OUT / "rans_replay.csv").open(encoding="utf8"))
    }
    fixed = {
        r["asset"]: r
        for r in csv.DictReader((OUT / "fixed_path.csv").open(encoding="utf8"))
    }
    rows = []
    for name in list(by_name) + (["ABeautifulGame"] if "--chess" in sys.argv else []):
        print("Start", name, flush=True)
        m = A.load_asset(name, offline=True)
        q, s = M.quantize_q16(m.pos)

        def verify(data, classic=False):
            with tempfile.TemporaryDirectory() as tmp:
                fn = Path(tmp) / "position.ns12"
                fn.write_bytes(data)
                if classic:
                    y, t, g, _ = C.decode_ns12_stream(mo, fn.read_bytes())
                    k = start = 0
                else:
                    y, t, g, k, start = decode(mo, fn.read_bytes())
            assert np.array_equal(q, y) and s.tobytes() == t.tobytes()
            assert np.array_equal(M.canonical_faces(m.faces), M.canonical_faces(g))
            return len(data), k, start

        raw, _, _ = verify(encode(mo, m, 0))
        b = encode(mo, m, 1)
        nb, n_uniq, index_cost = verify(b)
        same = ""
        if name != "ABeautifulGame":
            same = verify(
                C.encode_ns12_stream(
                    mo,
                    m.pos,
                    m.faces,
                    C.CODEC_MPARA_PLANES,
                    "gate_f",
                    N.OUTER_ZSTD,
                    island_reset=True,
                ),
                True,
            )[0]
        prev = int(fixed[name]["best_B"])
        rows.append(
            dict(
                asset=name,
                split=m.split,
                vertices=len(q),
                q16_unique=n_uniq,
                metadata_mask_links_B=index_cost,
                dict_raw_B=raw,
                dict_mpara_B=nb,
                gate_reset_zstd_B=same,
                pathB_B=int(fixed[name]["b_B"]),
                best_stream_B=prev,
                cpu_N1_B=by_name.get(name, {}).get("cpu_batch3_B", ""),
                saved_vs_best_B=prev - nb,
                saved_pct=round(100 * (1 - nb / prev), 4),
                q16_exact=True,
                cyclic_faces=True,
                sha256=hashlib.sha256(b).hexdigest(),
            )
        )
        print(rows[-1], flush=True)
        dump("position_dict", rows)
        gc.collect()


if __name__ == "__main__":
    main()
