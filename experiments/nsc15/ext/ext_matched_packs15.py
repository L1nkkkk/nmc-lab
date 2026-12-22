"""P3 Cross-Architecture Byte Breakdown & Matched-Budget (45/64/92/176 MB) Real Packages.

Combines real decoded NSC15 geometry (.n15) with real decoded NSC13 BC7/FNTC texture bundles (.ns13),
including per-group s4/s2/s1 adaptive mixing to hit 45, 64, 92, and 176 MB (+-1%) with physical bitstreams,
full byte accounting, and 3840x2160 OpenGL PBR evaluation.
"""
from __future__ import annotations

import argparse
import io
import json
import struct
import time
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

from ext_common import (
    DEFAULT_LIB,
    DEFAULT_NIGHT,
    DEFAULT_READY,
    decode_ns13_fixed,
    eval_gates,
    pose_metrics_free,
    write_csv,
)
import codec14 as C
import container13 as C13
import evaluate14 as E
import mesh14 as M
import render14 as R
import runtime_eval13 as old13
import surface15 as S
import trial15 as trial
import view15
from mesh14 import GS


def _pack_hybrid_ns13_n15(
    out_path: Path,
    asset: str,
    sc_src: GS.SceneAsset,
    n15_path: Path,
    ns13_by_tag: dict[str, dict[str, Any]],
    group_policy: dict[int, str],
) -> tuple[GS.SceneAsset, dict[str, Any], dict[str, int]]:
    """Physically combine .n15 geometry sections + per-group chosen .ns13 texture bundles into a real container."""
    rec_n15, _, _, meta15, _ = trial.decode(n15_path, M.library(DEFAULT_LIB), "cuda")
    # Preserve root transforms from source scene
    if len(rec_n15.instances) == len(sc_src.instances):
        rec_n15 = replace(
            rec_n15,
            instances=[replace(i, world_matrix=si.world_matrix.copy()) for i, si in zip(rec_n15.instances, sc_src.instances)],
        )

    # Read raw .n15 geometry sections verbatim (meta, rig, base, net/geom)
    _, raw_chunks_n15 = _read_raw_n15_sections(n15_path)
    geom_blob = C.pack(
        out_path.with_suffix(".geom.tmp"),
        {
            "name": asset,
            "experiment": meta15["experiment"],
            "spec": meta15.get("spec"),
            "format": "NSC15_GEOM_ONLY",
        },
        {k: raw_chunks_n15[k] for k in ("rig", "base", "net", "geom") if k in raw_chunks_n15},
    )
    geom_bin = out_path.with_suffix(".geom.tmp").read_bytes()
    out_path.with_suffix(".geom.tmp").unlink(missing_ok=True)

    # Collect selected unique texture bundles + aux bundles from chosen .ns13 packages
    base_tag = group_policy.get(-1, next(iter(group_policy.values())))
    dec_base = ns13_by_tag[base_tag]
    merged_dec = {
        "manifest": dict(dec_base["manifest"]),
        "unique_tex": [],
        "slot_to_uid": {},
        "aux_decoded": dec_base["aux_decoded"],
    }
    uid_map: dict[tuple[str, int], int] = {}
    slot_to_uid_base = dec_base["slot_to_uid"]
    norm_imgs = sorted({m.normal_img for m in sc_src.materials if m.normal_img is not None})
    img_to_gid = {img: i for i, img in enumerate(norm_imgs)}

    tex_blobs = []
    for m in sc_src.materials:
        sid = m.slot_id
        if not m.is_pbr_8ch or sid not in slot_to_uid_base:
            continue
        gid = img_to_gid.get(m.normal_img, 0)
        tag = group_policy.get(gid, base_tag)
        src_dec = ns13_by_tag[tag]
        src_uid = src_dec["slot_to_uid"][sid]
        key = (tag, src_uid)
        if key not in uid_map:
            tb = src_dec["unique_tex"][src_uid]
            uid_map[key] = len(merged_dec["unique_tex"])
            merged_dec["unique_tex"].append(tb)
            if tb["kind"] == "route_a":
                blob = (
                    C13._pack_mip_list(tb["mips_base_bc7"], 9)
                    + C13._pack_mip_list(tb["mips_orm_bc7"], 9)
                    + C13._pack_mip_list(tb["mips_norm_bc5"], 9)
                )
            else:
                blob = (
                    C13._pack_mip_list(tb["mips_f0"], 9)
                    + C13._pack_mip_list(tb["mips_f1"], 9)
                    + tb["W_fp16"].astype("<f2").tobytes()
                )
            tex_blobs.append(blob)
        merged_dec["slot_to_uid"][sid] = uid_map[key]

    aux_blob_parts = []
    for sid, ax in merged_dec["aux_decoded"].items():
        for k in ("em_mips_bc7", "cc_mips_bc4", "ho_mips_bc7"):
            if ax.get(k):
                aux_blob_parts.append(C13._pack_mip_list(ax[k], 9))
    aux_bin = b"".join(aux_blob_parts)
    tex_bin = b"".join(tex_blobs)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("geom.n15", geom_bin)
        z.writestr("tex.bin", tex_bin)
        z.writestr("aux.bin", aux_bin)
        z.writestr("policy.json", json.dumps({"n15": n15_path.name, "policy": group_policy}))

    res15 = json.loads((n15_path.parent / "result.json").read_text(encoding="utf-8"))
    base_F = int(res15["base_F"])
    src_F = int(res15["source_F"])
    sizes = {
        "base_F": int(base_F),
        "actual_base_ratio": float(base_F / max(1, src_F)),
        "B_base": int(raw_chunks_n15.get("base", b"") and len(raw_chunks_n15["base"])),
        "B_rig": int(raw_chunks_n15.get("rig", b"") and len(raw_chunks_n15["rig"])),
        "B_geom_res": int(len(raw_chunks_n15.get("geom", b"")) + len(raw_chunks_n15.get("net", b""))),
        "B_geom_pkg": len(geom_bin),
        "B_tex": len(tex_bin),
        "B_aux": len(aux_bin),
        "total_B": int(out_path.stat().st_size),
    }
    return rec_n15, merged_dec, sizes


def _read_raw_n15_sections(path: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    with path.open("rb") as f:
        if f.read(len(C.MAGIC)) != C.MAGIC:
            raise ValueError("Bad magic")
        (n,) = struct.unpack("<I", f.read(4))
        chunks = {}
        for k, size, _ in json.loads(f.read(n)):
            chunks[k] = f.read(size)
    meta = json.loads(zstd.ZstdDecompressor().decompress(chunks["meta"]))
    return meta, chunks


def eval_hybrid_pack(
    label: str,
    target_mb: float,
    rec: GS.SceneAsset,
    sc_src: GS.SceneAsset,
    merged_dec: dict[str, Any],
    sizes: dict[str, int],
    out_dir: Path,
    reps: int = 32,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    g_rows = pose_metrics_free(sc_src, rec, [0.25, 0.65, 0.85], 100000)
    ren = R.renderer(3840, 2160)
    gt = GS.evaluate_posed_primitives(sc_src, 0.25)
    posed = GS.evaluate_posed_primitives(rec, 0.25)
    cams = R.cameras(sc_src.name, gt)
    default_views = list(R.NEAR.get(sc_src.name.removesuffix("-4K"), {})) or ["arm_closeup", "leg_wing_closeup", "back_3q"]
    views = ["front_full", *default_views]

    ref_cfg, orig_tex = R.upload(ren, sc_src)
    rec_cfg, owned_tex = old13.upload_ns13_gpu_materials(ren, rec, merged_dec)

    v_rows = []
    alb_maes = []
    warm_ms = ""
    for k in views:
        light = "grazing_rim" if k in ("plate", "horn", "leg_wing_closeup") else "key_fill"
        y = R.frame(ren, gt, ref_cfg, sc_src.materials, cams[k], light, "pbr")
        yc = R.frame(ren, gt, ref_cfg, sc_src.materials, cams[k], light, "color")
        box = R.crop_box(y)
        l, t, r, b = map(int, box)
        z = R.frame(ren, posed, rec_cfg, rec.materials, cams[k], light, "pbr")
        zc = R.frame(ren, posed, rec_cfg, rec.materials, cams[k], light, "color")
        full = R.metrics(y, z)
        roi = R.metrics(y[t:b, l:r], z[t:b, l:r])
        alb_maes.append(float(np.abs(yc[:, :, :3].astype("i2") - zc[:, :, :3].astype("i2")).mean()))
        R.save(out_dir / f"{k}-ref.png", y)
        R.save(out_dir / f"{k}-pbr.png", z)
        R.save(out_dir / f"{k}-pbr-roi.png", z[t:b, l:r])
        err4 = np.minimum(255, 4 * np.abs(y[t:b, l:r, :3].astype("i2") - z[t:b, l:r, :3])).astype("u1")
        R.save(out_dir / f"{k}-err4.png", err4)
        if k == "front_full" and reps > 0:
            warm_ms = view15.draw_timing(ren, posed, rec_cfg, rec.materials, cams[k], "key_fill", reps)["p50_ms"]
        v_rows.append({
            "pack": label,
            "view": k,
            "psnr_db": full["psnr_db"],
            "roi_psnr_db": roi["psnr_db"],
            "iou": full["iou"],
            "roi_edge_corr": roi["edge_corr"],
            "roi_sharp_ratio": roi["sharp_ratio"],
            "albedo_mae_u8": alb_maes[-1],
        })
    write_csv(out_dir / "views.csv", v_rows)
    for tx in orig_tex + owned_tex:
        tx.release()
    ren.release()

    row = {
        "pack": label,
        "target_MB": target_mb,
        "actual_MB": sizes["total_B"] / 1e6,
        "pct_diff_from_target": (sizes["total_B"] / 1e6 - target_mb) / target_mb * 100.0 if target_mb > 0 else 0.0,
        "asset": sc_src.name,
        "draw_F": int(g_rows[0]["draw_F"]),
        "actual_base_ratio": sizes.get("actual_base_ratio", 0.0),
        "p99": max(x["p99"] for x in g_rows),
        "angle": max(x["angle"] for x in g_rows),
        "flips": max(x["reversed"] for x in g_rows),
        "degenerate": max(x["degenerate"] for x in g_rows),
        "lost": 0,
        "mean_db": float(np.mean([x["psnr_db"] for x in v_rows])),
        "min_frame_db": float(min(x["psnr_db"] for x in v_rows)),
        "worst_roi_db": float(min(x["roi_psnr_db"] for x in v_rows)),
        "min_edge": float(min(x["roi_edge_corr"] for x in v_rows)),
        "min_iou": float(min(x["iou"] for x in v_rows)),
        "min_sharp_ratio": float(min(x["roi_sharp_ratio"] for x in v_rows)),
        "max_sharp_ratio": float(max(x["roi_sharp_ratio"] for x in v_rows)),
        "max_albedo_mae_u8": float(max(alb_maes)),
        "draw4k_p50_ms": warm_ms,
        **sizes,
    }
    row.update(eval_gates(row))
    return row


def audit_all_stream_bytes(night: Path, out: Path) -> None:
    """Exact byte breakdown for all representative .n15 streams."""
    rows = []
    for p in sorted((night / "cases").glob("*/result.json")):
        cname = p.parent.name
        r = json.loads(p.read_text(encoding="utf-8"))
        if any(k in cname for k in ("primary-C-17", "primary-S-17", "primary-J-17", "primary-disp8-17", "primary-rebake-17", "quarter-disp8-17", "direct0.5-flat-17")):
            rows.append({
                "family": "NSC15",
                "name": cname,
                "asset": r["asset"],
                "base_F": r["base_F"],
                "draw_F": r["draw_F"],
                "B_base": r.get("B_base", 0),
                "B_rig_anim": r.get("B_rig", 0),
                "B_geom_or_net": r.get("B_geom", r.get("B_net", 0)),
                "B_tex_or_bank": r.get("texture_B", 0),
                "B_bc5_zstd": r.get("bc5_zstd_B", 0),
                "B_meta_hdr": r.get("B_meta", 0) + r.get("B_header", 0),
                "total_B": r["total_B"],
            })
    write_csv(out / "byte_breakdown_summary.csv", rows)


def _tex_blob_bytes(tb: dict[str, Any]) -> int:
    if tb["kind"] == "route_a":
        return len(
            C13._pack_mip_list(tb["mips_base_bc7"], 9)
            + C13._pack_mip_list(tb["mips_orm_bc7"], 9)
            + C13._pack_mip_list(tb["mips_norm_bc5"], 9)
        )
    return len(
        C13._pack_mip_list(tb["mips_f0"], 9)
        + C13._pack_mip_list(tb["mips_f1"], 9)
        + tb["W_fp16"].astype("<f2").tobytes()
    )


def _best_subset_policy(
    target_mb: float,
    tags: tuple[str, ...],
    grp_bytes: dict[str, list[int]],
    fixed_overhead_B: int,
) -> dict[int, str]:
    """Exact global search over all discrete rates across 9 groups to hit target_mb within +-1%."""
    target_B = int(round(target_mb * 1e6))
    ng = len(grp_bytes[tags[0]])
    k = len(tags)
    mat = np.array([[grp_bytes[t][g] for t in tags] for g in range(ng)], dtype=np.int64)  # (9, k)
    idx = np.arange(k ** ng, dtype=np.int64)
    totals = np.full(len(idx), fixed_overhead_B, dtype=np.int64)
    choices = np.zeros((len(idx), ng), dtype=np.int64)
    rem = idx.copy()
    for g in range(ng):
        col = rem % k
        choices[:, g] = col
        totals += mat[g, col]
        rem //= k
    best_i = int(np.argmin(np.abs(totals - target_B)))
    return {g: tags[int(choices[best_i, g])] for g in range(ng)}


def run_whirlwind_brackets(night: Path, ready: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    mo = M.library(DEFAULT_LIB)
    sc_ww = GS.load_glb_scene("Whirlwind-4K", ready / "Whirlwind-4K.glb")
    ns13_dir = Path(r"C:\Users\Link\Dev\NSCLab\nmc-lab\runs\nsc13-20261222T041000Z\packages")
    ns13_by_tag = {
        "s4": C13.load_ns13(ns13_dir / "RouteB_Q16_s4_4096.ns13"),
        "s2": C13.load_ns13(ns13_dir / "RouteB_Q16_s2_4096.ns13"),
        "s1": C13.load_ns13(ns13_dir / "RouteB_Q16_s1_4096.ns13"),
        "bc7": C13.load_ns13(ns13_dir / "RouteA_Q16_4096.ns13"),
    }

    norm_imgs = sorted({m.normal_img for m in sc_ww.materials if m.normal_img is not None})
    grp_bytes: dict[str, list[int]] = {}
    for tag, dec in ns13_by_tag.items():
        sizes_g = []
        for img in norm_imgs:
            m = next(x for x in sc_ww.materials if x.is_pbr_8ch and x.normal_img == img)
            uid = dec["slot_to_uid"][m.slot_id]
            sizes_g.append(_tex_blob_bytes(dec["unique_tex"][uid]))
        grp_bytes[tag] = sizes_g
    aux_fixed_B = sum(
        len(C13._pack_mip_list(ax[k], 9))
        for ax in ns13_by_tag["s4"]["aux_decoded"].values()
        for k in ("em_mips_bc7", "cc_mips_bc4", "ho_mips_bc7")
        if ax.get(k)
    )
    def geom_sz(n15_p: Path) -> int:
        return int(n15_p.stat().st_size)

    configs = [
        ("WW_45MB_C17_mix", 45.0, night / "cases" / "Whirlwind-4K-primary-C-17" / "surface.n15", ("s4", "s2", "s1", "bc7"), False),
        ("WW_45MB_quarter_mix", 45.0, night / "cases" / "Whirlwind-4K-quarter-disp8-17" / "surface.n15", ("s4", "s2", "s1", "bc7"), False),
        ("WW_64MB_C17_mix", 64.0, night / "cases" / "Whirlwind-4K-primary-C-17" / "surface.n15", ("s4", "s2", "s1", "bc7"), False),
        ("WW_64MB_quarter_mix", 64.0, night / "cases" / "Whirlwind-4K-quarter-disp8-17" / "surface.n15", ("s4", "s2", "s1", "bc7"), False),
        ("WW_92MB_C17_mix", 92.0, night / "cases" / "Whirlwind-4K-primary-C-17" / "surface.n15", ("s4", "s2", "s1", "bc7"), False),
        ("WW_92MB_quarter_mix", 92.0, night / "cases" / "Whirlwind-4K-quarter-disp8-17" / "surface.n15", ("s4", "s2", "s1", "bc7"), False),
        ("WW_176MB_C17_mix", 176.0, night / "cases" / "Whirlwind-4K-primary-C-17" / "surface.n15", ("s2", "s1", "bc7"), False),
        ("WW_176MB_direct50_mix", 176.0, night / "cases" / "Whirlwind-4K-direct0.5-flat-17" / "surface.n15", ("s2", "s1", "bc7"), False),
        ("WW_176MB_full_oct8N_mix", 176.0, night / "cases" / "Whirlwind-4K-direct1.0-flat-17" / "surface.n15", ("s2", "s1", "bc7"), True),
    ]

    from frame_probe import enc as oct_enc, dec as oct_dec
    oct_extra_B = 214_954

    results = []
    for label, tgt_mb, n15_p, tag_set, use_oct8 in configs:
        if not n15_p.exists():
            continue
        pol = _best_subset_policy(tgt_mb, tag_set, grp_bytes, aux_fixed_B + geom_sz(n15_p) + (oct_extra_B if use_oct8 else 0))
        pkg_p = out / f"{label}.zip"
        rec, merged_dec, sizes = _pack_hybrid_ns13_n15(pkg_p, "Whirlwind-4K", sc_ww, n15_p, ns13_by_tag, pol)
        if use_oct8:
            # Quantized oct8 vertex normals compressed independently (explicitly charged!)
            oct_parts = []
            extra = {}
            src_parts = M.parts(sc_ww)
            for j, (sp, rp) in enumerate(zip(src_parts, M.parts(rec))):
                ix = np.unique(sp.faces)
                if len(ix) == len(rp.pos):
                    q = oct_enc(sp.normals[ix])
                    extra[f"n{j}"] = q
                    n_q = oct_dec(q)
                    oct_parts.append(replace(rp, normals=n_q, tangents=GS._compute_fallback_tangents(rp.pos, n_q, rp.uv0, rp.faces)))
                else:
                    oct_parts.append(rp)
            rec = S.regroup(rec, oct_parts)
            oct_blob = C.freeze(extra)
            sizes["B_vertex_frame"] = len(oct_blob)
            sizes["total_B"] += len(oct_blob)
        else:
            sizes["B_vertex_frame"] = 0
        row = eval_hybrid_pack(label, tgt_mb, rec, sc_ww, merged_dec, sizes, out / label, reps=32)
        results.append(row)
        print(f"[PACK] {label}: {row['actual_MB']:.2f} MB (target {tgt_mb}, {row['pct_diff_from_target']:+.2f}%), P99={row['p99']:.1f}, ROI={row['worst_roi_db']:.2f} dB", flush=True)
    write_csv(out / "whirlwind_matched_brackets.csv", results)


def run_extra_packs(night: Path, ready: Path, out: Path) -> None:
    """Evaluate camera-guided 176 MB oct8N pack + Beast half-rebake/FNTC/BC7 packs."""
    from frame_probe import enc as oct_enc, dec as oct_dec

    sc_ww = GS.load_glb_scene("Whirlwind-4K", ready / "Whirlwind-4K.glb")
    ns13_dir = Path(r"C:\Users\Link\Dev\NSCLab\nmc-lab\runs\nsc13-20261222T041000Z\packages")
    ns13_ww = {
        "s2": C13.load_ns13(ns13_dir / "RouteB_Q16_s2_4096.ns13"),
        "s1": C13.load_ns13(ns13_dir / "RouteB_Q16_s1_4096.ns13"),
        "bc7": C13.load_ns13(ns13_dir / "RouteA_Q16_4096.ns13"),
    }
    norm_imgs = sorted({m.normal_img for m in sc_ww.materials if m.normal_img is not None})
    grp_bytes = {}
    for tag, dec in ns13_ww.items():
        grp_bytes[tag] = [
            _tex_blob_bytes(dec["unique_tex"][dec["slot_to_uid"][next(x for x in sc_ww.materials if x.is_pbr_8ch and x.normal_img == img).slot_id]])
            for img in norm_imgs
        ]
    aux_fixed_B = sum(
        len(C13._pack_mip_list(ax[k], 9))
        for ax in ns13_ww["s2"]["aux_decoded"].values()
        for k in ("em_mips_bc7", "cc_mips_bc4", "ho_mips_bc7")
        if ax.get(k)
    )
    n15_full = night / "cases" / "Whirlwind-4K-direct1.0-flat-17" / "surface.n15"
    fixed_B = aux_fixed_B + int(n15_full.stat().st_size) + 214_954
    # Pin hero groups (Arm, Body, Foot, Head, Joint, Armor) at >= s1, pick closest to 176.0 MB
    best_pol, best_err = None, 10**18
    for mask in range(1 << 9):
        pol = {g: ("s1" if ((mask >> g) & 1) else "s2") for g in range(9)}
        if not (pol[0] == "s1" and pol[2] == "s1" and pol[4] == "s1" and pol[5] == "s1"):
            continue
        tot = fixed_B + sum(grp_bytes[pol[g]][g] for g in range(9))
        if abs(tot - 176_000_000) < best_err:
            best_err = abs(tot - 176_000_000)
            best_pol = pol
    rows = []
    if best_pol is not None:
        rec, merged_dec, sizes = _pack_hybrid_ns13_n15(out / "WW_176MB_full_oct8N_guided.zip", "Whirlwind-4K", sc_ww, n15_full, ns13_ww, best_pol)
        oct_parts, extra = [], {}
        for j, (sp, rp) in enumerate(zip(M.parts(sc_ww), M.parts(rec))):
            ix = np.unique(sp.faces)
            if len(ix) == len(rp.pos):
                q = oct_enc(sp.normals[ix]); extra[f"n{j}"] = q
                n_q = oct_dec(q)
                oct_parts.append(replace(rp, normals=n_q, tangents=GS._compute_fallback_tangents(rp.pos, n_q, rp.uv0, rp.faces)))
            else:
                oct_parts.append(rp)
        rec = S.regroup(rec, oct_parts)
        oct_blob = C.freeze(extra)
        sizes["B_vertex_frame"] = len(oct_blob)
        sizes["total_B"] += len(oct_blob)
        row = eval_hybrid_pack("WW_176MB_full_oct8N_guided", 176.0, rec, sc_ww, merged_dec, sizes, out / "WW_176MB_full_oct8N_guided", reps=32)
        rows.append(row)
        print(f"[EXTRA] {row['pack']}: {row['actual_MB']:.2f} MB ({row['pct_diff_from_target']:+.2f}%), ROI={row['worst_roi_db']:.2f}, strict={row['pass_strict_any_ratio']}", flush=True)

    # Beast 50% base + FNTC s1 / BC7
    sc_b = GS.load_glb_scene("Beast", ready / "Beast.glb")
    ns13_b = {
        "s1": C13.load_ns13(Path(r"C:\Users\Link\Dev\NSCLab\nmc-lab\runs\nsc13-20261222T041000Z\packages_heldout\Beast_RouteB_s1_1024.ns13")),
        "bc7": C13.load_ns13(Path(r"C:\Users\Link\Dev\NSCLab\nmc-lab\runs\nsc13-20261222T041000Z\packages_heldout\Beast_RouteA_1024.ns13")),
    }
    for label, tag, n15_b in [
        ("Beast_half_s1", "s1", night / "extensions" / "high_rebake" / "Beast-half-rebake-17" / "surface.n15"),
        ("Beast_half_bc7", "bc7", night / "extensions" / "high_rebake" / "Beast-half-rebake-17" / "surface.n15"),
    ]:
        if n15_b.exists():
            rec, merged_dec, sizes = _pack_hybrid_ns13_n15(out / f"{label}.zip", "Beast", sc_b, n15_b, ns13_b, {-1: tag})
            row = eval_hybrid_pack(label, sizes["total_B"] / 1e6, rec, sc_b, merged_dec, sizes, out / label, reps=32)
            rows.append(row)
            print(f"[EXTRA] {row['pack']}: {row['actual_MB']:.2f} MB, P99={row['p99']:.1f}, ROI={row['worst_roi_db']:.2f}, edge={row['min_edge']:.3f}", flush=True)
    write_csv(out / "extra_packs_summary.csv", rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--night", type=Path, default=DEFAULT_NIGHT)
    p.add_argument("--ready", type=Path, default=DEFAULT_READY)
    p.add_argument("--out", type=Path, default=DEFAULT_NIGHT / "extensions" / "packs")
    p.add_argument("--extra-only", action="store_true")
    a = p.parse_args()
    if a.extra_only:
        run_extra_packs(a.night, a.ready, a.out)
        return
    audit_all_stream_bytes(a.night, a.out)
    run_whirlwind_brackets(a.night, a.ready, a.out)


if __name__ == "__main__":
    main()
