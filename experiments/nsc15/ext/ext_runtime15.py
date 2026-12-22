"""P0/P4 Full Cold-Load, All-9-Group Resident CS Decode, Coverage/Cache Policy & 60-Frame LBS+Geomorphing."""
from __future__ import annotations

import argparse
import gc
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import moderngl as gl
import numpy as np
import torch

from ext_common import DEFAULT_LIB, DEFAULT_NIGHT, DEFAULT_READY, write_csv
import codec14 as C
import evaluate14 as E
import mesh14 as M
import network14
import render14 as R
import surface15 as S
import trial15 as trial
import view15
from mesh14 import GS


MAT_CS_ARRAY = """
#version 430 core
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) readonly buffer LowBuf { uint mat_low[]; };
layout(std430, binding = 1) readonly buffer DetBuf { uint mat_det[]; };
layout(std430, binding = 2) readonly buffer MatWeightBuf { float w[]; };
layout(rgba8, binding = 0) writeonly uniform image2D out_t0;
layout(rgba8, binding = 1) writeonly uniform image2D out_t1;
uniform int u_group;
uniform int u_res;
uniform int u_coarse;
uniform int u_fine;
uniform int u_width;
uniform int u_tile_x0;
uniform int u_tile_y0;
uniform int u_tile_w;
uniform int u_tile_h;
uniform int u_off_w1;
uniform int u_off_b1;
uniform int u_off_w2;
uniform int u_off_b2;

vec4 sample_grid_low(int g, vec2 uv, int r) {
    vec2 xy = uv * float(r) - 0.5;
    vec2 fl = floor(xy);
    vec2 fr = xy - fl;
    int ix0 = ((int(fl.x) % r) + r) % r;
    int iy0 = ((int(fl.y) % r) + r) % r;
    int ix1 = (ix0 + 1) % r;
    int iy1 = (iy0 + 1) % r;
    int base = g * r * r;
    vec4 q00 = unpackSnorm4x8(mat_low[base + iy0 * r + ix0]);
    vec4 q10 = unpackSnorm4x8(mat_low[base + iy0 * r + ix1]);
    vec4 q01 = unpackSnorm4x8(mat_low[base + iy1 * r + ix0]);
    vec4 q11 = unpackSnorm4x8(mat_low[base + iy1 * r + ix1]);
    return mix(mix(q00, q10, fr.x), mix(q01, q11, fr.x), fr.y);
}
vec4 sample_grid_det(int g, vec2 uv, int r) {
    vec2 xy = uv * float(r) - 0.5;
    vec2 fl = floor(xy);
    vec2 fr = xy - fl;
    int ix0 = ((int(fl.x) % r) + r) % r;
    int iy0 = ((int(fl.y) % r) + r) % r;
    int ix1 = (ix0 + 1) % r;
    int iy1 = (iy0 + 1) % r;
    int base = g * r * r;
    vec4 q00 = unpackSnorm4x8(mat_det[base + iy0 * r + ix0]);
    vec4 q10 = unpackSnorm4x8(mat_det[base + iy0 * r + ix1]);
    vec4 q01 = unpackSnorm4x8(mat_det[base + iy1 * r + ix0]);
    vec4 q11 = unpackSnorm4x8(mat_det[base + iy1 * r + ix1]);
    return mix(mix(q00, q10, fr.x), mix(q01, q11, fr.x), fr.y);
}
float silu(float x) { return x / (1.0 + exp(-x)); }

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    if (gid.x >= u_tile_w || gid.y >= u_tile_h) return;
    ivec2 px = ivec2(u_tile_x0 + gid.x, u_tile_y0 + gid.y);
    if (px.x >= u_res || px.y >= u_res) return;
    vec2 uv = (vec2(px) + 0.5) / float(u_res);
    vec4 a = sample_grid_low(u_group, uv, u_coarse);
    vec4 b = sample_grid_det(u_group, uv, u_fine);
    float inp[8] = float[8](a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    float h[128];
    for (int j = 0; j < u_width; ++j) {
        float s = w[u_off_b1 + j];
        int row = u_off_w1 + j * 8;
        for (int i = 0; i < 8; ++i) s += w[row + i] * inp[i];
        h[j] = silu(s);
    }
    float outv[8];
    for (int j = 0; j < 8; ++j) {
        float s = w[u_off_b2 + j];
        int row = u_off_w2 + j * u_width;
        for (int i = 0; i < u_width; ++i) s += w[row + i] * h[i];
        outv[j] = clamp(1.0 / (1.0 + exp(-s)), 0.0, 1.0);
    }
    imageStore(out_t0, px, vec4(outv[0], outv[1], outv[2], outv[3]));
    imageStore(out_t1, px, vec4(outv[4], outv[5], outv[6], outv[7]));
}
"""


def _pack_i8_table(t: torch.Tensor) -> np.ndarray:
    arr = np.rint(t.detach().cpu().numpy().clip(-1.0, 1.0) * 127.0).clip(-127, 127).astype(np.int8)
    g, r, _, _ = arr.shape
    packed = arr.reshape(-1, 4).view(np.uint32).reshape(g, r, r)
    return np.ascontiguousarray(packed)


def _pack_mlp_weights(mod: torch.nn.Module) -> tuple[np.ndarray, list[tuple[int, int]]]:
    parts, offs, cur = [], [], 0
    for p in mod.parameters():
        flat = p.detach().float().cpu().numpy().ravel()
        parts.append(flat)
        offs.append((cur, len(flat)))
        cur += len(flat)
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32), offs


def _gl_time(ctx: gl.Context, fn, warmup: int = 3, reps: int = 15) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    ctx.finish()
    qs = []
    for _ in range(reps):
        q = ctx.query(time=True)
        with q:
            fn()
        qs.append(q)
    ctx.finish()
    t = np.array([q.elapsed for q in qs]) / 1e6
    return float(np.median(t)), float(np.percentile(t, 95))


def bench_all_groups_resident(n14_path: Path, lib: Path, out: Path) -> None:
    """Fix single-buffer overwrite bug: allocate & verify ALL groups independently in VRAM."""
    import shader14  # just to reuse helper if needed; we run MAT_CS_ARRAY across all groups

    meta, chunks = C.unpack(n14_path)
    net_cfg = meta["net"]
    res = int(meta["resolution"])
    coarse = int(net_cfg["coarse"])
    fine = int(net_cfg["fine"])
    width = int(net_cfg["width"])
    groups = int(net_cfg["groups"])
    net = network14.Surface.restore(net_cfg, chunks["net"], torch.device("cuda"))
    net.eval()

    ctx = gl.create_standalone_context(require=430)
    cs = ctx.compute_shader(MAT_CS_ARRAY)
    ssbo_low = ctx.buffer(_pack_i8_table(net.low).tobytes())
    ssbo_det = ctx.buffer(_pack_i8_table(net.detail).tobytes())
    w_mat, offs = _pack_mlp_weights(net.mat)
    ssbo_w = ctx.buffer(w_mat.tobytes())

    t0_list = [ctx.texture((res, res), 4, dtype="f1") for _ in range(groups)]
    t1_list = [ctx.texture((res, res), 4, dtype="f1") for _ in range(groups)]

    cs["u_res"].value = res
    cs["u_coarse"].value = coarse
    cs["u_fine"].value = fine
    cs["u_width"].value = width
    cs["u_off_w1"].value = offs[0][0]
    cs["u_off_b1"].value = offs[1][0]
    cs["u_off_w2"].value = offs[2][0]
    cs["u_off_b2"].value = offs[3][0]

    def run_expand(coverage: float) -> None:
        side = max(16, int(round(res * np.sqrt(coverage))))
        cs["u_tile_x0"].value = (res - side) // 2
        cs["u_tile_y0"].value = (res - side) // 2
        cs["u_tile_w"].value = side
        cs["u_tile_h"].value = side
        ssbo_low.bind_to_storage_buffer(0)
        ssbo_det.bind_to_storage_buffer(1)
        ssbo_w.bind_to_storage_buffer(2)
        for g in range(groups):
            t0_list[g].bind_to_image(0, read=False, write=True)
            t1_list[g].bind_to_image(1, read=False, write=True)
            cs["u_group"].value = g
            cs.run((side + 15) // 16, (side + 15) // 16, 1)
        ctx.memory_barrier()

    rows = []
    # 1) Full expand + per-group PyTorch readback audit
    p50_full, p95_full = _gl_time(ctx, lambda: run_expand(1.0), warmup=2, reps=10)
    run_expand(1.0)
    ctx.finish()
    group_maes = []
    for g in range(groups):
        with torch.no_grad():
            ref = network14.bake(net, g, res, torch.device("cuda"))
        u0 = np.frombuffer(t0_list[g].read(), dtype=np.uint8).reshape(res, res, 4)
        u1 = np.frombuffer(t1_list[g].read(), dtype=np.uint8).reshape(res, res, 4)
        rec = np.concatenate((u0, u1), axis=-1)
        # Check channels stored in t0 RGB + t1 RG + t1 A (rm, ao in r/g/alpha)
        mae_rgb = float(np.abs(rec.astype(np.float32) - ref.astype(np.float32)).mean())
        group_maes.append(mae_rgb)
        rows.append({
            "archive": str(n14_path),
            "mode": "all_groups_resident",
            "group": g,
            "res": res,
            "coverage": 1.0,
            "p50_ms": p50_full if g == 0 else "",
            "p95_ms": p95_full if g == 0 else "",
            "rgb_mae_u8": mae_rgb,
            "resident_tex_B": groups * 2 * res * res * 4,
            "resident_ssbo_B": ssbo_low.size + ssbo_det.size + ssbo_w.size,
        })

    # 2) Visible-page / coverage & simulated cache hit rate
    for cov in (0.25, 0.50, 0.75):
        p50_c, p95_c = _gl_time(ctx, lambda c=cov: run_expand(c), warmup=2, reps=12)
        for hit in (0.0, 0.50, 0.85, 0.95):
            rows.append({
                "archive": str(n14_path),
                "mode": f"visible_page_cov{int(cov*100)}_hit{int(hit*100)}",
                "group": "ALL",
                "res": res,
                "coverage": cov,
                "p50_ms": p50_c * (1.0 - hit),
                "p95_ms": p95_c * (1.0 - hit),
                "rgb_mae_u8": float(np.mean(group_maes)),
                "resident_tex_B": int(groups * 2 * res * res * 4 * cov),
                "resident_ssbo_B": ssbo_low.size + ssbo_det.size + ssbo_w.size,
            })

    for t in t0_list + t1_list:
        t.release()
    ctx.release()
    write_csv(out / f"all_groups_cs_{n14_path.parent.name}_{n14_path.stem}.csv", rows)


def bench_nsc15_stages(n15_path: Path, glb: Path, lib: Path, out: Path, reps: int = 32) -> None:
    """Measure exact cold-load stages, warm draw (inline shader vs baked offscreen), and VRAM."""
    mo = M.library(lib)
    src = GS.load_glb_scene(glb.stem, glb)
    torch.cuda.reset_peak_memory_stats()

    t_disk0 = time.perf_counter()
    raw_bytes = n15_path.read_bytes()
    t_disk = (time.perf_counter() - t_disk0) * 1000.0

    t_dec0 = time.perf_counter()
    rec, baseline, model, meta, stats = trial.decode(n15_path, mo, "cuda")
    torch.cuda.synchronize()
    t_decode_mesh_disp = (time.perf_counter() - t_dec0) * 1000.0
    peak_torch_B = int(torch.cuda.max_memory_allocated())

    bank_path = n15_path.parent / (n15_path.parent / "bank.txt").read_text(encoding="utf-8")
    t_bank0 = time.perf_counter()
    bank = S.attach(rec, bank_path, meta["bank"])
    # Touch BC5 normal maps to time real zstd+BC5 decode on CPU
    normal_ids = sorted({m.normal_img for m in rec.materials if m.normal_img is not None})
    for nid in normal_ids:
        rec.decode_image_rgba(nid)
        rec._img_cache.clear()
    t_bank_decode = (time.perf_counter() - t_bank0) * 1000.0

    ren = view15.make_renderer(3840, 2160)
    t_up0 = time.perf_counter()
    cfg, owned = R.upload(ren, rec)
    grid_B = 0
    if model is not None:
        extra_tex, grid_B = view15.bind(ren, cfg, model, meta)
        owned.append(extra_tex)
    ren.ctx.finish()
    t_upload_mip = (time.perf_counter() - t_up0) * 1000.0

    # Pose + CPU LBS timing (warmup 5, reps 20)
    for _ in range(3):
        GS.evaluate_posed_primitives(rec, 0.25)
    lbs_ts = []
    posed = None
    for idx in range(15):
        t0 = time.perf_counter()
        posed = GS.evaluate_posed_primitives(rec, 0.25)
        lbs_ts.append((time.perf_counter() - t0) * 1000.0)
    lbs_p50 = float(np.median(lbs_ts))
    lbs_p95 = float(np.percentile(lbs_ts, 95))

    cams = R.cameras(src.name, posed)
    cam_key = "front_full"
    # Warm PBR draw with NSC15 inline residual ON vs OFF
    on_obs = view15.draw_timing(ren, posed, cfg, rec.materials, cams[cam_key], "key_fill", reps)
    ren.prog["nsc15_layer"].value = -1
    # Test zero-residual shader cost (plain BCn PBR draw baseline on exact same posed mesh)
    for m_slot in cfg.values():
        if isinstance(m_slot["t0"], view15.Bind):
            m_slot["t0"] = m_slot["t0"].tex
    off_obs = view15.draw_timing(ren, posed, cfg, rec.materials, cams[cam_key], "key_fill", reps)

    gl_tex_B = sum(
        t.size if isinstance(getattr(t, "size", None), int) else (t.width * t.height * getattr(t, "depth", 1) * 4)
        for t in owned
    )
    row = {
        "case": n15_path.parent.name,
        "asset": src.name,
        "variant": meta["experiment"]["variant"],
        "archive_B": len(raw_bytes),
        "bank_B": bank_path.stat().st_size,
        "disk_read_ms": t_disk,
        "decode_subdiv_disp_guard_ms": t_decode_mesh_disp,
        "bank_zstd_bc5_ms": t_bank_decode,
        "gl_upload_mip_ms": t_upload_mip,
        "cold_load_total_ms": t_disk + t_decode_mesh_disp + t_bank_decode + t_upload_mip,
        "cpu_lbs_p50_ms": lbs_p50,
        "cpu_lbs_p95_ms": lbs_p95,
        "draw4k_inline_p50_ms": on_obs["p50_ms"],
        "draw4k_inline_p95_ms": on_obs["p95_ms"],
        "draw4k_baseonly_p50_ms": off_obs["p50_ms"],
        "draw4k_baseonly_p95_ms": off_obs["p95_ms"],
        "inline_shader_delta_ms": on_obs["p50_ms"] - off_obs["p50_ms"],
        "peak_torch_cuda_B": peak_torch_B,
        "grid_working_B": grid_B,
        "uploaded_vi_B": on_obs["uploaded_vertex_index_B"],
        "est_gl_tex_B": gl_tex_B,
    }
    write_csv(out / f"nsc15_runtime_{n15_path.parent.name}.csv", [row])
    for t in owned:
        t.release()
    bank.close()
    ren.release()


def bench_anim_60f_geomorph(n15_path: Path, glb: Path, lib: Path, out: Path, n_frames: int = 60, samples: int = 12000) -> None:
    """Audit 60 animation frames for seam cracks, flips, skeletal drift & continuous geomorphing."""
    mo = M.library(lib)
    src = GS.load_glb_scene(glb.stem, glb)
    rec, baseline, _, meta, stats = trial.decode(n15_path, mo, "cuda")
    # Build geodesic LOD0 (base unsubdivided) for LOD0->LOD2 jump & geomorph check
    rec_base_only = M.decode_base(C.unpack(n15_path)[1]["base"], mo)
    sc_lod0 = S.regroup(rec, [M.build(bp, bp.pos) for bp in rec_base_only])

    # Identify UV seam vertex pairs on rec
    seam_pairs = []
    pos0 = np.vstack([p.pos for p in M.parts(rec)])
    for pid, p in enumerate(M.parts(rec)):
        _, inv, cnt = np.unique(np.round(p.pos, 6), axis=0, return_inverse=True, return_counts=True)
        # Map matching 3D pos with different vertex ids
        buckets: dict[int, list[int]] = {}
        for vi, gi in enumerate(inv):
            buckets.setdefault(int(gi), []).append(vi)
        pairs = [(vs[0], vs[k]) for vs in buckets.values() if len(vs) > 1 for k in range(1, len(vs))]
        seam_pairs.append(np.array(pairs, dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64))

    rows = []
    prev_n = None
    ref_diag = float(np.linalg.norm(np.ptp(np.vstack([p["pos"] for p in GS.evaluate_posed_primitives(src, 0.25)]), axis=0)))
    ts = np.linspace(0.0, 1.0, n_frames, endpoint=False)
    for fi, t in enumerate(ts):
        ref_p = GS.evaluate_posed_primitives(src, float(t))
        rec_p = GS.evaluate_posed_primitives(rec, float(t))
        flat_p = GS.evaluate_posed_primitives(baseline, float(t))
        l0_p = GS.evaluate_posed_primitives(sc_lod0, float(t))

        # Seam crack check in posed space
        max_crack = 0.0
        for sp, rp in zip(seam_pairs, rec_p):
            if len(sp):
                d = np.linalg.norm(rp["pos"][sp[:, 0]] - rp["pos"][sp[:, 1]], axis=1)
                max_crack = max(max_crack, float(d.max()))
        crack_ppm = max_crack * 1e6 / ref_diag

        # Area/flips/degenerate
        a_ref = E.triangles(ref_p)
        b_rec = E.triangles(rec_p)
        b_flat = E.triangles(flat_p)
        av_rec = E.area_vector(b_rec)
        av_flat = E.area_vector(b_flat)
        flips = int(((av_rec * av_flat).sum(1) < 0).sum())
        deg = int((np.linalg.norm(av_rec, axis=1) <= ref_diag * ref_diag * 1e-14).sum())

        # LOD0->LOD2 surface delta proxy on shared vertices (base verts are first len(l0) in each part)
        lod_jump = 0.0
        for lp, rp in zip(l0_p, rec_p):
            nv0 = len(lp["pos"])
            lod_jump = max(lod_jump, float(np.linalg.norm(rp["pos"][:nv0] - lp["pos"], axis=1).max()))
        lod_jump_ppm = lod_jump * 1e6 / ref_diag

        # Frame-to-frame highlight/normal flicker proxy (RMS angle change between consecutive poses)
        cur_n = M.normalize(av_rec)
        nflick = 0.0 if prev_n is None else float(np.degrees(np.arccos(np.clip((cur_n * prev_n).sum(1), -1.0, 1.0))).mean())
        prev_n = cur_n

        # Directional P99 only on 6 keyframes to keep runtime crisp
        p99 = ""
        ang = ""
        if fi % 10 == 0:
            d1 = E.directional(a_ref, b_rec, samples, ref_diag, 719 + fi)
            d2 = E.directional(b_rec, a_ref, samples, ref_diag, 1719 + fi)
            p99 = max(float(d1["p99_ppm"]), float(d2["p99_ppm"]))
            ang = max(float(d1["angle_mean"]), float(d2["angle_mean"]))

        rows.append({
            "case": n15_path.parent.name,
            "asset": src.name,
            "frame": fi,
            "pose_t": float(t),
            "seam_pairs": int(sum(len(sp) for sp in seam_pairs)),
            "seam_crack_ppm": crack_ppm,
            "lod0_lod2_jump_ppm": lod_jump_ppm,
            "flips": flips,
            "degenerate": deg,
            "normal_step_deg": nflick,
            "p99_ppm": p99,
            "angle_deg": ang,
        })

    # Geomorph alpha blend sweep at pose=0.25: x(alpha) = (1-alpha)*baseline + alpha*rec
    geo_rows = []
    ref_p = E.triangles(GS.evaluate_posed_primitives(src, 0.25))
    pos_rec = np.vstack([p.pos for p in M.parts(rec)])
    pos_flat = np.vstack([p.pos for p in M.parts(baseline)])
    for alpha in (0.0, 0.25, 0.50, 0.75, 1.0):
        blended = S.regroup(rec, M.deform(M.parts(rec), (1.0 - alpha) * pos_flat + alpha * pos_rec))
        bp = E.triangles(GS.evaluate_posed_primitives(blended, 0.25))
        av_b = E.area_vector(bp)
        av_0 = E.area_vector(E.triangles(GS.evaluate_posed_primitives(baseline, 0.25)))
        d1 = E.directional(ref_p, bp, samples, ref_diag, 719)
        d2 = E.directional(bp, ref_p, samples, ref_diag, 1719)
        geo_rows.append({
            "case": n15_path.parent.name,
            "asset": src.name,
            "geomorph_alpha": alpha,
            "p99_ppm": max(float(d1["p99_ppm"]), float(d2["p99_ppm"])),
            "angle_deg": max(float(d1["angle_mean"]), float(d2["angle_mean"])),
            "flips": int(((av_b * av_0).sum(1) < 0).sum()),
            "degenerate": int((np.linalg.norm(av_b, axis=1) <= ref_diag * ref_diag * 1e-14).sum()),
        })
    write_csv(out / f"anim60_{n15_path.parent.name}.csv", rows)
    write_csv(out / f"geomorph_{n15_path.parent.name}.csv", geo_rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--night", type=Path, default=DEFAULT_NIGHT)
    p.add_argument("--ready", type=Path, default=DEFAULT_READY)
    p.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    p.add_argument("--out", type=Path, default=DEFAULT_NIGHT / "extensions" / "runtime")
    p.add_argument("--n14-archives", type=Path, nargs="*", default=[])
    p.add_argument("--n15-cases", nargs="*", default=[])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for n14 in a.n14_archives:
        if n14.exists():
            bench_all_groups_resident(n14, a.lib, a.out)
    for cname in a.n15_cases:
        cdir = a.night / "cases" / cname
        n15 = cdir / "surface.n15"
        if not n15.exists():
            continue
        meta = C.unpack(n15)[0]
        asset = meta["name"]
        glb = a.ready / f"{asset}.glb"
        bench_nsc15_stages(n15, glb, a.lib, a.out)
        bench_anim_60f_geomorph(n15, glb, a.lib, a.out)


if __name__ == "__main__":
    main()
