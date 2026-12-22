"""Verify NSC 12 geometry streams, CPU vertex layout and FP32-Q16 differences. No GPU required."""

import csv
import gc
import hashlib
import sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
E = Path(sys.argv[1]).resolve() / "experiments/nsc12"
sys.path.insert(0, str(E))
import assets_nsc12 as A
import container as N
import mesh_ops as M
import nsc12_codecs as C


def read(name):
    with open(E / "results" / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def dump(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def changed_faces(x, y, f):
    a, s = M.face_normals(x, f)
    b, t = M.face_normals(y, f)
    valid = s > 0
    flip = valid & ((a * b).sum(1) < 0)
    flat = valid & (t <= 1e-30)
    return flip, flat, s


def main():
    mo = M.MeshOpt(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    streams = read("streams")
    results = []
    for record in read("assets"):
        if record["split"] == "stress":
            continue
        name = record["name"]
        m = A.load_asset(name, offline=True)
        assert m.file_sha256[:16] == record["sha256"]
        n = len(m.pos)
        q, scale = M.quantize_q16(m.pos)
        vb = mo.encode_vertices(np.pad(q, ((0, 0), (0, 1))))
        dec8 = mo.decode_vertices(vb, n, 8)
        wrong = int(np.any(dec8[:, :3] != q, axis=1).sum())
        correct = int(np.any(dec8.view("<u2")[:, :3] != q, axis=1).sum())
        assert correct == 0
        b = min(
            (r for r in streams if r["asset"] == name and r["codec"] == "meshopt_v1"),
            key=lambda r: int(r["total_B"]),
        )
        path = next(
            r
            for r in streams
            if r["asset"] == name and r["tag"] == "pathB_raw_planes_zstd"
        )
        print("Checking", name, "Q16 errors before/after", wrong, correct, flush=True)
        stats = {}
        for label, r, codec in [
            ("mo", b, C.CODEC_MESHOPT_V1),
            ("b", path, C.CODEC_MPARA_PLANES),
        ]:
            oc = next(key for key, x in N.OUTER_NAMES.items() if x == r["outer"])
            data = C.encode_ns12_stream(mo, m.pos, m.faces, codec, r["order"], oc)
            gc.collect()
            q2, s2, f2, _ = C.decode_ns12_stream(mo, data)
            gc.collect()
            np.testing.assert_array_equal(q, q2)
            assert s2.tobytes() == scale.tobytes()
            np.testing.assert_array_equal(
                M.canonical_faces(f2), M.canonical_faces(m.faces)
            )
            sha = hashlib.sha256(data).hexdigest()[:16]
            stats.update(
                {
                    f"{label}_B": len(data),
                    f"{label}_sha16": sha,
                    f"{label}_diff_B": len(data) - int(r["total_B"]),
                    f"{label}_hash_match": sha == r["sha256"],
                }
            )
        dec = M.dequantize_q16(q2, s2)
        flip, flat, area = changed_faces(m.pos, dec, m.faces)
        results.append(
            dict(
                asset=name,
                vertices=n,
                faces=len(m.faces),
                raw_3_bytes_mismatched=wrong,
                as_3_u16_mismatched=correct,
                best_meshopt=b["tag"],
                **stats,
                q16_exact_both=True,
                cyclic_faces_exact_both=True,
                q16_flips=int(flip.sum()),
                q16_new_deg=int(flat.sum()),
                flips_area_ppm=round(float(area[flip].sum() / area.sum() * 1e6), 6),
                asset_table_match=bool(
                    int(record["q16_flips"]) == flip.sum()
                    and int(record["q16_new_deg"]) == flat.sum()
                ),
            )
        )
        dump("recheck", results)
        print(results[-1], flush=True)


if __name__ == "__main__":
    main()
