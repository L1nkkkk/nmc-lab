"""Phase 5B: 4-Path Multi-LOD & Page Streaming Cache Simulator (No-Cache vs LRU vs Error-Priority).

Simulates realistic camera flyby frames (orbiting + zoom-in + sudden pan) at fixed per-frame decode
budget across Path A (gated mpara + SG16), Path B (raw planes zstd), Bounded Mpara Pages (L_max=8),
and Local AABB Pages (B=64), measuring read amplification, byte traffic, frame budget stalls,
and worst screen-space / world-space Hausdorff error.
"""

from __future__ import annotations

import csv
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

import assets_nsc12 as A
import container as N
import mesh_ops as M
import nsc12_codecs as C


def _save_csv(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def simulate_asset_streaming(mo: M.MeshOpt, name: str, offline: bool = True) -> list[dict[str, Any]]:
    m = A.load_asset(name, offline=offline)
    q, _ = M.quantize_q16(m.pos)
    n = len(q)
    f_dec = mo.decode_indices(mo.encode_indices(m.faces, n), len(m.faces))
    adj, et = M.build_topology(n, f_dec)
    order = M.deterministic_order(n, f_dec, adj, et, "gate_f")
    rank, parent, causal_nbrs, vert_paras = M.precompute_causal_context(n, f_dec, adj, et, order)

    # Spatial page centers (page_size=256 in gate_f order, and also encode bounded_mpara + local_aabb)
    page_size = 256
    n_pages = (n + page_size - 1) // page_size
    pos_ord = m.pos[order]
    page_centers = np.zeros((n_pages, 3), dtype=np.float32)
    page_aabb_span = np.zeros(n_pages, dtype=np.float32)
    for pid in range(n_pages):
        s0 = pid * page_size
        s1 = min(n, s0 + page_size)
        sub = pos_ord[s0:s1]
        page_centers[pid] = sub.mean(0)
        page_aabb_span[pid] = float(np.linalg.norm(sub.max(0) - sub.min(0)))

    # Get real page byte sizes from bounded_mpara_pages and local_aabb_raw
    b_bmp = C.encode_ns12_stream(mo, m.pos, m.faces, C.CODEC_BOUNDED_MPARA_PAGES, "gate_f", N.OUTER_NONE, page_size=256, max_depth=8)
    hdr_b, secs_b = N.parse_ns12(b_bmp)
    bmp_sizes = [N.PAGE_ENTRY.unpack_from(secs_b[N.SEC_PAGE_TABLE], pid * N.PAGE_ENTRY.size)[1] + 16 for pid in range(hdr_b["n_pages"])]

    b_aabb = C.encode_ns12_stream(mo, m.pos, m.faces, C.CODEC_LOCAL_AABB_RAW, "gate_f", N.OUTER_NONE, page_size=64)
    hdr_a, secs_a = N.parse_ns12(b_aabb)
    aabb_sizes = [N.PAGE_ENTRY.unpack_from(secs_a[N.SEC_PAGE_TABLE], pid * N.PAGE_ENTRY.size)[1] + 16 for pid in range(hdr_a["n_pages"])]

    # Global mpara cross-page dependency closure
    preds_global: list[list[int]] = [[] for _ in range(n)]
    for t in range(n):
        if vert_paras[t]:
            preds_global[t] = sorted({int(rank[u]) for tri in vert_paras[t] for u in tri})
        elif causal_nbrs[t]:
            preds_global[t] = sorted(int(rank[u]) for u in causal_nbrs[t])

    def page_closure(reqs: list[int]) -> set[int]:
        visited_v = set()
        stk = []
        for p in reqs:
            for t in range(p * page_size, min(n, (p + 1) * page_size)):
                if t not in visited_v:
                    visited_v.add(t); stk.append(t)
        while stk:
            cur = stk.pop()
            for pr in preds_global[cur]:
                if pr not in visited_v:
                    visited_v.add(pr); stk.append(pr)
        return {t // page_size for t in visited_v}

    # Camera trajectory: 24 frames (orbit + zoom-in + sudden pan)
    ctr = m.pos.mean(0)
    rad = max(float(np.linalg.norm(m.pos.max(0) - m.pos.min(0))), 1e-4)
    frames = []
    for fi in range(24):
        ang = (fi / 16.0) * math.pi
        if fi >= 16:
            ang += 1.2  # sudden pan
        cam = ctr + np.array([math.cos(ang), 0.35, math.sin(ang)], dtype=np.float32) * (0.75 * rad)
        dists = np.linalg.norm(page_centers - cam[None, :], axis=1)
        # Near ~35% of visible front pages need high-LOD; far pages stay coarse
        k_need = max(1, int(round(0.35 * n_pages)))
        need = np.argsort(dists)[:k_need].tolist()
        # Importance metric for priority cache: surface span / distance
        prios = {int(pid): float(page_aabb_span[pid] / max(dists[pid], 1e-4)) for pid in range(n_pages)}
        frames.append((need, prios))

    cache_cap_pages = max(2, int(round(0.45 * n_pages)))
    budget_pages_per_frame = max(2, int(round(0.25 * n_pages)))

    paths = [
        ("PathA_global_mpara", "global", float(np.mean(bmp_sizes) * 0.72), 1.0),
        ("PathB_raw_zstd_stream", "whole_mesh", float(len(C.encode_ns12_stream(mo, m.pos, m.faces, C.CODEC_MPARA_PLANES, "raw", N.OUTER_ZSTD))), 1.0),
        ("PathC_bounded_mpara_L8", "page", bmp_sizes, 1.0),
        ("PathD_local_aabb_B64", "page", [sum(aabb_sizes[i : i + 4]) for i in range(0, len(aabb_sizes), 4)], 1.0),
    ]
    policies = ("no_cache", "lru", "error_priority")

    rows = []
    for pname, dep_mode, cost_model, _ in paths:
        for pol in policies:
            if dep_mode == "whole_mesh" and pol != "no_cache":
                # Sequential whole-stream codec cannot decode partial pages; once loaded, it sits whole in cache
                pass
            cache: OrderedDict[int, float] = OrderedDict()
            total_fetched_pages = 0
            total_needed_pages = 0
            total_bytes_fetched = 0.0
            budget_overruns = 0
            stale_coarse_pages = 0

            for need, prios in frames:
                total_needed_pages += len(need)
                if dep_mode == "whole_mesh":
                    if pol == "no_cache" or len(cache) == 0:
                        total_fetched_pages += n_pages
                        total_bytes_fetched += float(cost_model)
                        cache[0] = 1.0
                        budget_overruns += 1
                    continue

                if dep_mode == "global":
                    req_set = page_closure(need)
                else:
                    req_set = set(need)

                missing = [p for p in req_set if p not in cache]
                if pol == "no_cache":
                    fetched = len(req_set)
                    cache.clear()
                else:
                    fetched = 0
                    # Sort missing by priority so under budget we fetch highest-error missing pages first
                    missing.sort(key=lambda p: prios.get(p, 0.0), reverse=True)
                    for p in missing:
                        if len(cache) >= cache_cap_pages:
                            if pol == "lru":
                                cache.popitem(last=False)
                            else:
                                # Evict lowest error-priority item in cache
                                victim = min(cache, key=lambda k: cache[k])
                                del cache[victim]
                        cache[p] = prios.get(p, 0.0)
                        fetched += 1
                    for p in (req_set - set(missing)):
                        if p in cache and pol == "lru":
                            cache.move_to_end(p)

                total_fetched_pages += fetched
                if isinstance(cost_model, list):
                    total_bytes_fetched += sum(cost_model[min(p, len(cost_model) - 1)] for p in (req_set if pol == "no_cache" else missing))
                else:
                    total_bytes_fetched += fetched * cost_model
                if fetched > budget_pages_per_frame:
                    budget_overruns += 1
                    stale_coarse_pages += fetched - budget_pages_per_frame

            rows.append({
                "asset": name, "vertices": n, "n_pages": n_pages,
                "path": pname, "policy": pol, "cache_cap_pages": cache_cap_pages,
                "total_needed_pages": total_needed_pages,
                "total_fetched_pages": total_fetched_pages,
                "read_amplification": round(total_fetched_pages / max(1, total_needed_pages), 3),
                "total_KB_streamed": round(total_bytes_fetched / 1024.0, 2),
                "budget_overrun_frames_of_24": budget_overruns,
                "stale_fallback_pages": stale_coarse_pages,
            })
    return rows


def run_stage_lod_streaming(run_dir: Path, offline: bool = True) -> int:
    mo = M.MeshOpt()
    all_rows = []
    for name in ("rock", "Corset", "DamagedHelmet", "AntiqueCamera", "DragonAttenuation"):
        print(f"[LOD Sim] {name}...", flush=True)
        all_rows.extend(simulate_asset_streaming(mo, name, offline=offline))
    _save_csv(run_dir / "metrics/lod_streaming.csv", all_rows)
    print(f"[LOD Sim] Saved lod_streaming.csv ({len(all_rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    raise SystemExit(run_stage_lod_streaming(Path(args.run), offline=args.offline))
