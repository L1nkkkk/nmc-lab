"""Additional non-ML controls for exactly the same dictionary, causal residuals, and rANS coder."""

import sys
import numpy as np
import csv
from pathlib import Path
from recheck import A, M, N, C, OUT, dump
from fresh_inputs import load
from position_dict import packdict, unpackdict, META, DICT_ID
import stage_neural as S
import neural_nsc12 as NL
import struct, tempfile, constriction
from types import SimpleNamespace


def pdf(table, mode):
    rows = (
        np.frombuffer(table, dtype="<u2" if mode == 4 else "u1")
        .reshape(-1, 17)
        .astype(np.float64)
    )
    return rows / rows.sum(axis=1, keepdims=True)


def encode(mo, m):
    q, s = M.quantize_q16(m.pos)
    ib = N.encode_index_section(mo, m.faces, len(q), N.CONTRACT_RENDER_EQUIV)
    f, _ = N.decode_index_section(mo, ib)
    u, ref, mask, idx = packdict(q)
    x = SimpleNamespace(pos=u.astype(np.float32), faces=ref[f])
    d = NL.extract_mpara_causal_dataset(x.pos, x.faces, mo, "gate_f", island_reset=True)
    assert np.array_equal(u, d["q"])
    cats = d["mag_bins"].ravel()
    for mode in (4, 5):
        ids = np.zeros(len(cats), dtype=np.int32) if mode == 4 else d["ctx_ids"].ravel()
        hist = np.stack(
            [
                np.bincount(cats[ids == k], minlength=17) + 0.5
                for k in range(1 if mode == 4 else 32)
            ]
        )
        probs = hist / hist.sum(axis=1, keepdims=True)
        levels = 65535 if mode == 4 else 255
        table = (
            np.rint(probs * levels)
            .clip(1, levels)
            .astype("<u2" if mode == 4 else "u1")
            .tobytes()
        )
        p = pdf(table, mode)[ids]
        inner, _ = S.pack_n1_disk_blob(mo, x, d, table, p, is_amortized=False)
        pos = N.parse_ns12(inner)[1][N.SEC_POS]
        section = META.pack(mode, len(u), len(mask), len(idx)) + mask + idx + pos
        yield N.pack_ns12(
            len(q),
            len(f),
            s,
            N.CONTRACT_RENDER_EQUIV,
            DICT_ID,
            N.OUTER_ZSTD,
            {N.SEC_INDEX: ib, N.SEC_POS: section},
        )


def decode(mo, buf):
    h, secs = N.parse_ns12(buf)
    f, _ = N.decode_index_section(mo, secs[N.SEC_INDEX])
    b = secs[N.SEC_POS]
    mode, k, l1, l2 = META.unpack_from(b)
    off = META.size
    ref = unpackdict(h["n_verts"], b[off : off + l1], b[off + l1 : off + l1 + l2])
    pos = b[off + l1 + l2 :]
    _, tlen, alen = struct.unpack_from("<BII", pos)
    counts = NL._quantize_probs_12bit(pdf(pos[9 : 9 + tlen], mode))
    probs = counts.astype(np.float64) / 4096.0
    words = pos[9 + tlen : 9 + tlen + alen]
    bp = np.unpackbits(np.frombuffer(pos[9 + tlen + alen :], "u1"), bitorder="little")
    dec = constriction.stream.stack.AnsCoder(np.frombuffer(words, dtype=np.uint32))
    fam = constriction.stream.model.Categorical(perfect=False)
    inner_f = mo.decode_indices(mo.encode_indices(ref[f], k), len(f))
    adj, et = M.build_topology(k, inner_f)
    order = M.deterministic_order(k, inner_f, adj, et, "gate_f")
    _, p, nb, tri = M.precompute_causal_context(k, inner_f, adj, et, order)
    u = np.zeros((k, 3), dtype="<u2")
    cur = 0
    pm = 0.0
    for t in range(k):
        ct = 0
        if mode == 5:
            sp = 0.0
            if tri[t]:
                preds = np.array(
                    [
                        np.clip(u[a].astype(np.int64) + u[b] - u[c], 0, 65535)
                        for a, b, c in tri[t]
                    ],
                    np.float32,
                )
                sp = float((np.ptp(preds, axis=0) / 65535.0).max())
            spb = 0 if sp == 0 else (1 if sp < 0.002 else (2 if sp < 0.015 else 3))
            pmb = 0 if pm < 2 else (1 if pm < 6 else (2 if pm < 10 else 3))
            ct = 16 * bool(tri[t]) + 4 * spb + pmb
        mag = dec.decode(fam, probs[[ct, ct, ct]])
        pm = float(np.float32(mag.mean() / 16.0)) * 16
        err = []
        for a in mag.tolist():
            v = 0
            if a:
                v = 1 << (a - 1)
                for j in range(a - 1):
                    v += int(bp[cur]) << j
                    cur += 1
            err.append((v >> 1) ^ -(v & 1))
        pred = C.predict_step(u, t, order, p, nb, tri, island_reset=True)
        u[order[t]] = ((pred + err) & 65535).astype("<u2")
    assert 0 <= len(bp) - cur < 8
    return u[ref], h["scale"], f


def main():
    mo = M.MeshOpt(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    rows = []
    for tab in ("dict_neural", "fresh_neural"):
        for r in csv.DictReader((OUT / (tab + ".csv")).open(encoding="utf8")):
            name = r["asset"]
            m = (
                load(name)
                if tab == "fresh_neural"
                else A.load_asset(name, offline=True)
            )
            q, s = M.quantize_q16(m.pos)
            size = []
            for b in encode(mo, m):
                with tempfile.TemporaryDirectory() as td:
                    path = Path(td) / "tbl.ns12"
                    path.write_bytes(b)
                    q2, s2, f2 = decode(mo, path.read_bytes())
                    assert (
                        np.array_equal(q, q2)
                        and s.tobytes() == s2.tobytes()
                        and np.array_equal(
                            M.canonical_faces(f2), M.canonical_faces(m.faces)
                        )
                    )
                    size.append(len(b))
            best = min(int(r["best_non_neural_B"]), *size)
            ml = int(r["dict_n1_B"])
            rows.append(
                dict(
                    asset=name,
                    split=m.split,
                    static_B=size[0],
                    ctx32_B=size[1],
                    learned_B=ml,
                    vs_table_saved_B=min(size) - ml,
                    best_trad_incl_tables_B=best,
                    vs_best_saved_B=best - ml,
                    exact_q16_both=True,
                    cyclic_faces_both=True,
                )
            )
            dump("table_rans", rows)
            print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
