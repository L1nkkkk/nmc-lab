"""Fit and causally replay NSC 12 N1 after lossless position dictionary compression. CPU seed 17.
Re-encode the collapsed topology using pinned meshoptimizer on both sides so the existing
N1 routines agree on the order. This intermediate topology is derived, never transmitted.
"""

import sys
import numpy as np
import csv
import hashlib
from pathlib import Path
from recheck import A, M, N, C, OUT, dump
from position_dict import packdict, unpackdict, META, DICT_ID
import stage_neural as S
import neural_nsc12 as NL
import struct, tempfile, time, torch
from types import SimpleNamespace


def encode(mo, m):
    q, s = M.quantize_q16(m.pos)
    ib = N.encode_index_section(mo, m.faces, len(q), N.CONTRACT_RENDER_EQUIV)
    f, _ = N.decode_index_section(mo, ib)
    u, ref, mask, idx = packdict(q)
    x = SimpleNamespace(pos=u.astype(np.float32), faces=ref[f])
    d = NL.extract_mpara_causal_dataset(x.pos, x.faces, mo, "gate_f", island_reset=True)
    assert np.array_equal(u, d["q"])
    net, mu, sd, _ = NL.train_mag_mlp(
        d["feats"], d["mag_bins"], seed=17, epochs=35, hidden=16, layers=1, device="cpu"
    )
    w, net, mu, sd = NL.serialize_and_reload_mlp(net, mu, sd, dtype="f2")
    p = S._eval_mlp_probs(net, d["feats"].reshape(-1, 12), mu, sd, batch3=True)
    ns12, _ = S.pack_n1_disk_blob(mo, x, d, w, p, is_amortized=False)
    pos = N.parse_ns12(ns12)[1][N.SEC_POS]
    no_net = N.outer_compress(C.pack_byte_planes(d["zz"]), N.OUTER_ZSTD)

    def bundle(mode, payload):
        b = META.pack(mode, len(u), len(mask), len(idx)) + mask + idx + payload
        return N.pack_ns12(
            len(q),
            len(f),
            s,
            N.CONTRACT_RENDER_EQUIV,
            DICT_ID,
            N.OUTER_ZSTD,
            {N.SEC_INDEX: ib, N.SEC_POS: b},
        )

    return bundle(2, pos), bundle(3, no_net), len(w)


def decode(mo, buf):
    h, secs = N.parse_ns12(buf)
    assert h["pos_codec"] == DICT_ID
    f, _ = N.decode_index_section(mo, secs[N.SEC_INDEX])
    b = secs[N.SEC_POS]
    mode, k, l1, l2 = META.unpack_from(b)
    off = META.size
    ref = unpackdict(h["n_verts"], b[off : off + l1], b[off + l1 : off + l1 + l2])
    payload = b[off + l1 + l2 :]
    inner_ib = N.encode_index_section(mo, ref[f], k, N.CONTRACT_RENDER_EQUIV)
    if mode == 2:
        inner = N.pack_ns12(
            k,
            len(f),
            h["scale"],
            N.CONTRACT_RENDER_EQUIV,
            C.CODEC_RANS_N1,
            N.OUTER_NONE,
            {N.SEC_INDEX: inner_ib, N.SEC_POS: payload},
            1,
            min(k, 65535),
            16,
            0,
        )
        u, _, _, _ = S.verify_true_autoregressive_decode_mlp(mo, inner, wt_dtype="f2")
    elif mode == 3:
        pos = struct.pack("<B3x", C.ORDER_NAMES.index("gate_f")) + payload
        inner = N.pack_ns12(
            k,
            len(f),
            h["scale"],
            N.CONTRACT_RENDER_EQUIV,
            C.CODEC_MPARA_PLANES,
            N.OUTER_ZSTD,
            {N.SEC_INDEX: inner_ib, N.SEC_POS: pos},
            0,
            64,
            16,
            8,
        )
        u, _, _, _ = C.decode_ns12_stream(mo, inner)
    else:
        raise ValueError(mode)
    return u[ref], h["scale"], f


def main():
    torch.set_num_threads(1)
    from fresh_inputs import load

    fresh = "--fresh" in sys.argv
    args = [a for a in sys.argv[2:] if a != "--fresh"]
    mo = M.MeshOpt(Path(args[0]) if args else None)
    table = "fresh_test.csv" if fresh else "position_dict.csv"
    results = []
    for r in csv.DictReader((OUT / table).open(encoding="utf8")):
        name = r["asset"]
        if name == "ABeautifulGame":
            continue
        print("Fitting", name, flush=True)
        m = load(name) if fresh else A.load_asset(name, offline=True)
        q, s = M.quantize_q16(m.pos)
        learned, plain, wbytes = encode(mo, m)
        times = []
        for buf in (learned, plain):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.ns12"
                path.write_bytes(buf)
                bs = path.read_bytes()
                t = time.perf_counter()
                q2, s2, f2 = decode(mo, bs)
                times.append(round(time.perf_counter() - t, 4))
                assert np.array_equal(q2, q) and s2.tobytes() == s.tobytes()
                assert np.array_equal(M.canonical_faces(f2), M.canonical_faces(m.faces))
        other = (
            [int(r["best_control_B"])]
            if fresh
            else [int(r["best_stream_B"]), int(r["gate_reset_zstd_B"])]
        )
        nonlearned = min(
            int(r["dict_raw_B"]), int(r["dict_mpara_B"]), len(plain), *other
        )
        results.append(
            dict(
                asset=name,
                split=m.split,
                seed=17,
                weights_B=wbytes,
                dict_n1_B=len(learned),
                dict_same_resid_zstd_B=len(plain),
                dict_mpara_B=r["dict_mpara_B"],
                best_non_neural_B=nonlearned,
                saved_same_resid_B=len(plain) - len(learned),
                saved_vs_best_B=nonlearned - len(learned),
                cpu_n1_s=times[0],
                cpu_zstd_s=times[1],
                exact_q16_both=True,
                cyclic_faces_both=True,
                sha256=hashlib.sha256(learned).hexdigest(),
            )
        )
        print(results[-1], flush=True)
        dump("fresh_neural" if fresh else "dict_neural", results)


if __name__ == "__main__":
    main()
