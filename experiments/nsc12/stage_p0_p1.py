"""Phase 1 & Phase 2: Strong same-input baselines, dual-path A/B + ablations, meshlet AABB vs halo,
and bounded-depth dependency pages across dev (3), unseen (10), and stress (11) assets.
"""

from __future__ import annotations

import csv
import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np

import assets_nsc12 as A
import nsc12_codecs as C
import container as N
import mesh_ops as M


def _save_csv(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_stage_baselines_and_ablations(run_dir: Path, include_large: bool = True, offline: bool = True):
    mo = M.MeshOpt()
    stream_dir = run_dir / "streams"
    stream_dir.mkdir(parents=True, exist_ok=True)

    asset_names = list(A.DEV_ASSETS) + list(A.UNSEEN_ASSETS)
    if not include_large:
        asset_names = [a for a in asset_names if a != "ABeautifulGame"]

    stream_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    meshlet_rows: list[dict[str, Any]] = []
    dep_rows: list[dict[str, Any]] = []

    for name in asset_names:
        m = A.load_asset(name, offline=offline)
        q_ref, s_ref = M.quantize_q16(m.pos)
        n = len(q_ref)
        print(f"[P0/P1] {name} ({m.split}) V={n} F={len(m.faces)}", flush=True)

        # 1. Strong meshoptimizer v1 L3 baselines across 6 orders x {none, zlib6, zstd, lz4}
        orders_mo = ["raw", "bfs_f", "gate_f", "fetch", "cache_then_fetch", "spatial_sort"]
        # For 944k ABeautifulGame, run core orders + zstd/zlib6/none cleanly
        outer_list = [N.OUTER_NONE, N.OUTER_ZLIB6, N.OUTER_ZSTD, N.OUTER_LZ4] if n < 200_000 else [N.OUTER_NONE, N.OUTER_ZLIB6, N.OUTER_ZSTD]

        def record_variant(cid: int, ord_n: str, out_c: int, tag: str, **kw):
            t_enc0 = time.perf_counter_ns()
            blob = C.encode_ns12_stream(mo, m.pos, m.faces, cid, order_name=ord_n, outer_codec=out_c, **kw)
            enc_ms = (time.perf_counter_ns() - t_enc0) / 1e6

            # Independent decode check from disk
            spath = stream_dir / f"{name}__{tag}.ns12"
            spath.write_bytes(blob)
            raw_disk = spath.read_bytes()
            t_dec0 = time.perf_counter_ns()
            q_rec, s_rec, f_rec, _hdr = C.decode_ns12_stream(mo, raw_disk)
            dec_ms = (time.perf_counter_ns() - t_dec0) / 1e6

            assert np.array_equal(q_ref, q_rec), f"Q16 mismatch {name} {tag}"
            assert s_ref.tobytes() == s_rec.tobytes(), f"Scale mismatch {name} {tag}"
            assert np.array_equal(M.canonical_faces(m.faces), M.canonical_faces(f_rec)), f"Face mismatch {name} {tag}"

            bd = N.inspect_ns12(raw_disk)
            idx_b = bd.sections_B.get("index", 0)
            pos_b = bd.sections_B.get("position", 0)
            pt_b = bd.sections_B.get("page_table", 0)
            stream_rows.append({
                "asset": name, "split": m.split, "family": m.family,
                "vertices": n, "faces": len(m.faces),
                "tag": tag, "codec": C.CODEC_NAMES[cid], "order": ord_n,
                "outer": N.OUTER_NAMES[out_c],
                "total_B": bd.total_B, "header_dir_B": bd.header_dir_B,
                "index_B": idx_b, "pos_B": pos_b, "page_table_B": pt_b,
                "bpv_pos": round((pos_b + pt_b) / n, 4),
                "bpv_total": round(bd.total_B / n, 4),
                "encode_ms": round(enc_ms, 2), "decode_ms": round(dec_ms, 2),
                "exact_q16": True, "sha256": bd.sha256[:16],
            })
            return bd

        for ord_n in orders_mo:
            for out_c in outer_list:
                record_variant(C.CODEC_MESHOPT_V1, ord_n, out_c, f"mo_{ord_n}_{N.OUTER_NAMES[out_c]}")

        # 2. Raw Q16 uncompressed / compressed baseline
        for out_c in (N.OUTER_NONE, N.OUTER_ZLIB6, N.OUTER_ZSTD):
            record_variant(C.CODEC_RAW_Q16, "raw", out_c, f"rawq16_{N.OUTER_NAMES[out_c]}")

        # 3. GPU-parallel local_aabb_raw (B=64, B=128) on raw and gate_f
        for pg_sz in (64, 128) if n < 500_000 else (64,):
            for ord_n in ("raw", "gate_f") if n < 500_000 else ("raw",):
                record_variant(C.CODEC_LOCAL_AABB_RAW, ord_n, N.OUTER_NONE, f"aabb_{ord_n}_B{pg_sz}", page_size=pg_sz)
                if pg_sz == 64:
                    record_variant(C.CODEC_LOCAL_AABB_RAW, ord_n, N.OUTER_ZLIB6, f"aabb_{ord_n}_B{pg_sz}_zlib6", page_size=pg_sz)

        # 4. Path A (gate_f + mpara + SG16/8/32), Path B (raw + mpara + planes + zlib6/zstd),
        #    CMP, TangentFrame, OutlierSplit, and cross-ablations
        record_variant(C.CODEC_MPARA_SG, "gate_f", N.OUTER_NONE, "pathA_gate_sg16", subgroup_size=16, island_reset=False)
        record_variant(C.CODEC_MPARA_SG, "gate_f", N.OUTER_NONE, "pathA_gate_sg16_reset", subgroup_size=16, island_reset=True)
        record_variant(C.CODEC_MPARA_SG, "gate_f", N.OUTER_ZLIB6, "pathA_gate_sg16_zlib6", subgroup_size=16, island_reset=False)
        record_variant(C.CODEC_MPARA_SG, "gate_f", N.OUTER_ZSTD, "pathA_gate_sg16_zstd", subgroup_size=16, island_reset=False)
        record_variant(C.CODEC_MPARA_PLANES, "raw", N.OUTER_ZLIB6, "pathB_raw_planes_zlib6")
        record_variant(C.CODEC_MPARA_PLANES, "raw", N.OUTER_ZSTD, "pathB_raw_planes_zstd")
        record_variant(C.CODEC_OUTLIER_SPLIT_SG, "gate_f", N.OUTER_NONE, "outsplit_gate_sg16", subgroup_size=16, island_reset=True)
        record_variant(C.CODEC_OUTLIER_SPLIT_SG, "gate_f", N.OUTER_ZLIB6, "outsplit_gate_sg16_zlib6", subgroup_size=16, island_reset=True)

        if n < 500_000:
            record_variant(C.CODEC_MPARA_SG, "gate_f_canon", N.OUTER_NONE, "pathA_gatecanon_sg16_reset", subgroup_size=16, island_reset=True)
            record_variant(C.CODEC_MPARA_SG, "gate_f", N.OUTER_NONE, "gate_sg8", subgroup_size=8, island_reset=True)
            record_variant(C.CODEC_MPARA_SG, "gate_f", N.OUTER_NONE, "gate_sg32", subgroup_size=32, island_reset=True)
            for ord_n in ("raw", "bfs_f", "fetch", "cache_then_fetch"):
                record_variant(C.CODEC_MPARA_SG, ord_n, N.OUTER_NONE, f"mpara_{ord_n}_sg16", subgroup_size=16)
            record_variant(C.CODEC_MPARA_PLANES, "gate_f", N.OUTER_ZLIB6, "gate_planes_zlib6")
            record_variant(C.CODEC_MPARA_CMP_SG, "gate_f", N.OUTER_NONE, "cmp_gate_sg16", subgroup_size=16, island_reset=True, cmp_mode=True)
            record_variant(C.CODEC_TANGENT_FRAME_SG, "gate_f", N.OUTER_NONE, "tframe_gate_sg16", subgroup_size=16, island_reset=True)

        # 5. Meshlet dedup vs halo AABB accounting
        if n <= 200_000:
            meshlets = mo.build_meshlets(m.pos, m.faces, max_verts=64, max_tris=96)
            seen = np.zeros(n, dtype=bool)
            m_order = []
            halo_pos_B = 0
            halo_verts = 0
            for vids, _ltri in meshlets:
                halo_verts += len(vids)
                halo_pos_B += len(C.pack_local_aabb_blocks(q_ref[vids], block=64))
                for vid in vids:
                    if not seen[vid]:
                        seen[vid] = True
                        m_order.append(int(vid))
            for vid in range(n):
                if not seen[vid]:
                    m_order.append(vid)
            m_ord_arr = np.array(m_order, dtype=np.int32)
            dedup_pos_B = len(C.pack_local_aabb_blocks(q_ref[m_ord_arr], block=64))
            # Page directory (16B/meshlet) + remap cost if dedup order cannot be derived from F
            dir_B = len(meshlets) * 16
            meshlet_rows.append({
                "asset": name, "split": m.split, "vertices": n, "meshlets": len(meshlets),
                "halo_vertices": halo_verts, "dup_ratio": round(halo_verts / n, 4),
                "dedup_pos_only_B": dedup_pos_B + 52 + dir_B,
                "halo_pos_only_B": halo_pos_B + 52 + dir_B,
                "dedup_bpv": round((dedup_pos_B + 52 + dir_B) / n, 4),
                "halo_bpv": round((halo_pos_B + 52 + dir_B) / n, 4),
            })

        # 6. Dependency DAGs + Bounded-Depth Paged Formats (L_max in {2, 4, 8, 16})
        if n <= 200_000:
            ib_sec = N.encode_index_section(mo, m.faces, n, N.CONTRACT_RENDER_EQUIV)
            f_dec, _ = N.decode_index_section(mo, ib_sec)
            adj, et = M.build_topology(n, f_dec)
            for ord_n in ("raw", "bfs_f", "gate_f"):
                order = M.deterministic_order(n, f_dec, adj, et, ord_n)
                rank, parent, nb, para = M.precompute_causal_context(n, f_dec, adj, et, order)
                for mode_s in ("mpara", "island_reset"):
                    if mode_s == "island_reset" and ord_n != "gate_f":
                        continue
                    ds = M.compute_dependency_stats(order, rank, parent, nb, para, mode_s, page_size=256)
                    dep_rows.append({
                        "asset": name, "split": m.split, "vertices": n,
                        "order": ord_n, "mode": mode_s, "page_size": 256, "max_depth_limit": 0,
                        **ds, "total_B": "", "bpv_pos": "",
                    })
            for pg_sz in (128, 256):
                for lmax in (2, 4, 8, 16):
                    tag = f"bmp_B{pg_sz}_L{lmax}"
                    bd = record_variant(
                        C.CODEC_BOUNDED_MPARA_PAGES, "gate_f", N.OUTER_NONE, tag,
                        page_size=pg_sz, max_depth=lmax, subgroup_size=16,
                    )
                    # Also test with outer zlib6 on pages
                    record_variant(
                        C.CODEC_BOUNDED_MPARA_PAGES, "gate_f", N.OUTER_ZLIB6, tag + "_zlib6",
                        page_size=pg_sz, max_depth=lmax, subgroup_size=16,
                    )
                    dep_rows.append({
                        "asset": name, "split": m.split, "vertices": n,
                        "order": "gate_f", "mode": f"bounded_L{lmax}", "page_size": pg_sz,
                        "max_depth_limit": lmax, "levels": lmax, "roots": "", "max_width": "",
                        "avg_width": "", "cross_page_vertices": 0, "para_cov": "",
                        "total_B": bd.total_B, "bpv_pos": round((bd.sections_B["position"] + bd.sections_B["page_table"]) / n, 4),
                    })

        # Flush CSVs incrementally per asset for resume safety
        _save_csv(run_dir / "metrics/streams.csv", stream_rows)
        if meshlet_rows:
            _save_csv(run_dir / "metrics/meshlets.csv", meshlet_rows)
        if dep_rows:
            _save_csv(run_dir / "metrics/dependency.csv", dep_rows)

    # Save quick ablation summary
    ablation_rows = [r for r in stream_rows if r["split"] != "stress"]
    _save_csv(run_dir / "metrics/ablations.csv", ablation_rows)
    return len(stream_rows)
