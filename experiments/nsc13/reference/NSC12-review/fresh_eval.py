"""Test the fixed raw-order dictionary predictor against fixed Path B plus controls on additional inputs."""

import sys
import numpy as np
import csv
import gc
import hashlib
from pathlib import Path
from recheck import M, N, C, OUT, dump, changed_faces
from fresh_inputs import load
import position_dict as P
import struct, tempfile


def test(mo, m):
    q, s = M.quantize_q16(m.pos)

    def check(q2, s2, f2):
        assert np.array_equal(q2, q) and s2.tobytes() == s.tobytes()
        assert np.array_equal(M.canonical_faces(f2), M.canonical_faces(m.faces))

    def verify_disk(data, kind):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "data.ns12"
            path.write_bytes(data)
            b = path.read_bytes()
            if kind == "classic":
                q2, s2, f2, _ = C.decode_ns12_stream(mo, b)
                check(q2, s2, f2)
            else:
                q2, s2, f2, k, link = P.decode(mo, b)
                check(q2, s2, f2)
                return k, link

    options = {}
    # Rewrap existing payloads, paying identical header, index, remap and directory costs.
    for cid, orders, ocs in [
        (C.CODEC_MESHOPT_V1, C.ORDER_NAMES, N.OUTER_NAMES),
        (C.CODEC_RAW_Q16, ["raw"], [0, 1, 2]),
        (C.CODEC_MPARA_PLANES, ["raw", "gate_f"], [1, 2]),
        (C.CODEC_MPARA_SG, ["gate_f"], [0, 1, 2]),
    ]:
        for order in orders:
            data = C.encode_ns12_stream(mo, m.pos, m.faces, cid, order, N.OUTER_NONE)
            h, segs = N.parse_ns12(data)
            pos = segs[N.SEC_POS]
            start = (
                8 + struct.unpack_from("<I", pos, 4)[0]
                if cid == C.CODEC_MESHOPT_V1
                else 4
            )
            for oc in ocs:
                secs = {
                    **segs,
                    N.SEC_POS: pos[:start] + N.outer_compress(pos[start:], oc),
                }
                b = N.pack_ns12(
                    len(m.pos),
                    len(m.faces),
                    s,
                    h["contract"],
                    cid,
                    oc,
                    secs,
                    h["n_pages"],
                    h["page_size"],
                    h["subgroup_size"],
                    h["flags"],
                )
                if oc == 0:
                    assert b == data
                options[(cid, order, oc)] = b
    kt = min(options, key=lambda k: len(options[k]))
    km = min(
        (k for k in options if k[0] == C.CODEC_MESHOPT_V1),
        key=lambda k: len(options[k]),
    )
    kb = (C.CODEC_MPARA_PLANES, "raw", N.OUTER_ZSTD)
    for key in set([kt, km, kb]):
        verify_disk(options[key], "classic")
    cand = P.encode(mo, m, 1)
    k, link = verify_disk(cand, "dictionary")
    raw = P.encode(mo, m, 0)
    verify_disk(raw, "dictionary")
    flip, deg, _ = changed_faces(m.pos, M.dequantize_q16(q, s), m.faces)
    return dict(
        asset=m.name,
        vertices=len(q),
        q16_unique=k,
        metadata_mask_links_B=link,
        candidates=len(options),
        mo_B=len(options[km]),
        pathB_B=len(options[kb]),
        best_control="_".join((C.CODEC_NAMES[kt[0]], kt[1], N.OUTER_NAMES[kt[2]])),
        best_control_B=len(options[kt]),
        dict_raw_B=len(raw),
        dict_mpara_B=len(cand),
        saved_vs_pathB_pct=round(100 * (1 - len(cand) / len(options[kb])), 4),
        saved_vs_best_pct=round(100 * (1 - len(cand) / len(options[kt])), 4),
        q16_exact=True,
        cyclic_faces=True,
        flips=int(flip.sum()),
        new_deg=int(deg.sum()),
        sha256=hashlib.sha256(cand).hexdigest(),
    )


def main():
    mo = M.MeshOpt(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    rows = []
    for row in csv.DictReader((OUT / "fresh_inputs.csv").open(encoding="utf8")):
        if row["status"] != "ok":
            continue
        m = load(row["asset"])
        assert row["sha256"] == m.file_sha256
        rows.append(test(mo, m))
        print(rows[-1], flush=True)
        dump("fresh_test", rows)
        gc.collect()


if __name__ == "__main__":
    main()
