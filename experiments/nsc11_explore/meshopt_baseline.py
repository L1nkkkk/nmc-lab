"""Measure fair traditional meshoptimizer v0.25 vertex codec baselines on Q16 targets.

Run under WSL2 using the compiled bin/libmeshoptimizer.so from a completed review/full run.
Note: meshopt_encodeVertexBuffer requires vertex_size % 4 == 0, so Q16 XYZ (6 B) is padded
to 8 B (u2x4 with 4th component = 0), which meshoptimizer v1 encodes with 0 bits for the zero channel.
"""

import argparse
import csv
import ctypes as c
import gzip
import json
import struct
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
import sys
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments/nsc"))

from blocks import quantize  # noqa: E402
from explore_predictors import build_topology, deterministic_order, load_mesh  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--so", type=Path, required=True, help="Path to libmeshoptimizer.so")
    parser.add_argument("--cache", type=Path, default=REPO / "data/nsc")
    parser.add_argument("--out", type=Path, default=REPO / "runs/nsc11-explore-pilot")
    args = parser.parse_args()

    mo = c.CDLL(str(args.so))
    mo.meshopt_encodeVertexBufferBound.restype = c.c_size_t
    mo.meshopt_encodeVertexBufferBound.argtypes = [c.c_size_t, c.c_size_t]
    mo.meshopt_encodeVertexBufferLevel.restype = c.c_size_t
    mo.meshopt_encodeVertexBufferLevel.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_size_t, c.c_int, c.c_int]
    mo.meshopt_decodeVertexBuffer.restype = c.c_int
    mo.meshopt_decodeVertexBuffer.argtypes = [c.c_void_p, c.c_size_t, c.c_size_t, c.c_void_p, c.c_size_t]
    mo.meshopt_spatialSortRemap.restype = None
    mo.meshopt_spatialSortRemap.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_size_t]

    rows = []
    for asset in ("rock", "BoomBox", "Corset"):
        pos, faces = load_mesh(asset, args.cache)
        q, scale = quantize(pos)
        n = len(q)
        adj, edge_tris = build_topology(n, faces)

        # Compute spatialSortRemap order (note: requires transmitting permutation or remapping F)
        remap = np.empty(n, dtype=np.uint32)
        pos_c = np.ascontiguousarray(pos, dtype=np.float32)
        mo.meshopt_spatialSortRemap(remap.ctypes.data, pos_c.ctypes.data, n, 12)
        spatial_order = np.empty(n, dtype=np.int32)
        spatial_order[remap] = np.arange(n, dtype=np.int32)

        orders = {
            "raw": np.arange(n, dtype=np.int32),
            "bfs_f": deterministic_order(n, faces, adj, edge_tris, "bfs_f"),
            "gate_f": deterministic_order(n, faces, adj, edge_tris, "gate_f"),
            "spatial_sort": spatial_order,
        }

        for ord_name, order in orders.items():
            q_ord = q[order]
            q8 = np.zeros((n, 4), dtype="<u2")
            q8[:, :3] = q_ord
            q8 = np.ascontiguousarray(q8)
            bound = mo.meshopt_encodeVertexBufferBound(n, 8)
            for ver, lvl in ((0, 2), (1, 2), (1, 3)):
                buf = c.create_string_buffer(bound)
                sz = mo.meshopt_encodeVertexBufferLevel(buf, bound, q8.ctypes.data, n, 8, lvl, ver)
                assert sz > 0
                raw_blob = buf.raw[:sz]
                # Verify exact decode and measure 21-rep decode time
                dst = np.empty((n, 4), dtype="<u2")
                lat = []
                for _ in range(21):
                    t0 = time.perf_counter_ns()
                    rc = mo.meshopt_decodeVertexBuffer(dst.ctypes.data, n, 8, raw_blob, sz)
                    lat.append((time.perf_counter_ns() - t0) / 1e6)
                    assert rc == 0
                assert np.array_equal(dst[:, :3], q_ord)
                z_blob = zlib.compress(raw_blob, 6)
                # Include 24B scale header (6*f32 + n) = 36B header equivalent for fair stream comparison
                hdr = 36
                rows.append({
                    "asset": asset,
                    "vertices": n,
                    "order": ord_name,
                    "order_free_from_F": ord_name != "spatial_sort",
                    "codec": f"meshopt_v{ver}_L{lvl}",
                    "meshopt_B": sz + hdr,
                    "meshopt_zlib6_B": len(z_blob) + hdr,
                    "bpv_raw": round((sz + hdr) / n, 4),
                    "bpv_zlib6": round((len(z_blob) + hdr) / n, 4),
                    "decode_p50_ms": round(float(np.median(lat)), 4),
                    "exact_q16": True,
                })
                print(
                    f"{asset:8s} {ord_name:12s} v{ver}L{lvl} | meshopt={sz+hdr:6d} B ({(sz+hdr)/n:.3f} B/v) | "
                    f"+zlib6={len(z_blob)+hdr:6d} B ({(len(z_blob)+hdr)/n:.3f} B/v) | dec={np.median(lat):.3f}ms"
                )

    out_csv = args.out / "meshopt_baselines.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Saved", out_csv)


if __name__ == "__main__":
    main()
