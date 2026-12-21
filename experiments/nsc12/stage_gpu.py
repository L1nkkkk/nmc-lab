"""Phase 3: Full RTX 5060 Ti GPU Compute Decode vs C++ meshoptimizer CPU Decode vs Raw Float32 Upload + Draw.

Measures:
- Native GL 4.30 Compute decode of real NS12 bitstreams (`local_aabb_raw`, `bounded_mpara_pages` L_max in {4,8,16})
- Native C++ meshoptimizer.dll decode + VBO upload + first draw
- Raw pre-decoded Float32 VBO upload + draw
- Cold pipeline compile vs fresh-asset first-draw vs resident cached-draw vs VRAM working-set page-swap churn
- Hardware VRAM & temperature telemetry via nvidia-smi
"""

from __future__ import annotations

import csv
import subprocess
import time
from pathlib import Path
from typing import Any

import moderngl as gl
import numpy as np

import assets_nsc12 as A
import container as N
import gpu_nsc12 as G
import mesh_ops as M
import nsc12_codecs as C


def _save_csv(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,clocks.current.sm,clocks.current.memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "vram_used_MiB": int(parts[1]),
            "vram_free_MiB": int(parts[2]),
            "vram_total_MiB": int(parts[3]),
            "temp_C": int(parts[4]),
            "sm_MHz": int(parts[5]),
            "mem_MHz": int(parts[6]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def bench_cpu_meshopt_and_float32_baselines(
    ctx: gl.Context,
    mo: M.MeshOpt,
    asset_name: str,
    m: A.AssetMesh,
    reps: int = 31,
) -> dict[str, Any]:
    """Measure native C++ meshoptimizer.dll decode + VBO upload + first draw, and raw Float32 VBO upload + draw."""
    n = len(m.pos)
    q, scale = M.quantize_q16(m.pos)
    ib_blob = mo.encode_indices(m.faces, n)
    q4 = np.pad(q.astype(np.uint16), ((0, 0), (0, 1)))
    vb_blob = mo.encode_vertices(q4)
    pos4 = np.hstack([M.dequantize_q16(q, scale), np.ones((n, 1), dtype=np.float32)]).astype(np.float32)
    f_u4 = np.ascontiguousarray(m.faces, dtype=np.uint32)

    fbo = ctx.simple_framebuffer((512, 512))
    draw_prog = ctx.program(vertex_shader=G.DRAW_VERT, fragment_shader=G.DRAW_FRAG)
    draw_prog["u_mvp"].write(G._ortho_mvp(m.pos).tobytes())
    fbo.use()

    # Warmup GL raster pipeline once before measuring fresh buffer allocation + upload + draw
    _b0 = ctx.buffer(pos4[:min(n, 64)].tobytes())
    _i0 = ctx.buffer(f_u4[:min(len(f_u4), 64)].tobytes())
    _v0 = ctx.vertex_array(draw_prog, [(_b0, "4f", "in_pos")], index_buffer=_i0)
    fbo.clear(0.0, 0.0, 0.0, 1.0)
    _v0.render(gl.TRIANGLES)
    ctx.finish()
    _v0.release(); _b0.release(); _i0.release()

    # 1. C++ meshoptimizer.dll CPU decode (vb + ib) + dequant + Float32 VBO upload + first draw
    cpp_dec_times = []
    cpp_first_draw_times = []
    for _ in range(15):
        t0 = time.perf_counter_ns()
        q_dec = mo.decode_vertices(vb_blob, n, 8)[:, :3]
        f_dec = mo.decode_indices(ib_blob, len(f_u4))
        pos_dec = M.dequantize_q16(q_dec, scale)
        p4 = np.hstack([pos_dec, np.ones((n, 1), dtype=np.float32)]).astype(np.float32)
        t1 = time.perf_counter_ns()
        b_vbo = ctx.buffer(p4.tobytes())
        b_ibo = ctx.buffer(np.ascontiguousarray(f_dec, dtype=np.uint32).tobytes())
        vao = ctx.vertex_array(draw_prog, [(b_vbo, "4f", "in_pos")], index_buffer=b_ibo)
        fbo.clear(0.0, 0.0, 0.0, 1.0)
        vao.render(gl.TRIANGLES)
        ctx.finish()
        t2 = time.perf_counter_ns()
        vao.release(); b_vbo.release(); b_ibo.release()
        cpp_dec_times.append((t1 - t0) / 1e6)
        cpp_first_draw_times.append((t2 - t0) / 1e6)

    # 2. Pre-decoded Float32 VBO upload + first draw + cached draw
    f32_first_times = []
    for _ in range(15):
        t0 = time.perf_counter_ns()
        b_vbo = ctx.buffer(pos4.tobytes())
        b_ibo = ctx.buffer(f_u4.tobytes())
        vao = ctx.vertex_array(draw_prog, [(b_vbo, "4f", "in_pos")], index_buffer=b_ibo)
        fbo.clear(0.0, 0.0, 0.0, 1.0)
        vao.render(gl.TRIANGLES)
        ctx.finish()
        t1 = time.perf_counter_ns()
        vao.release(); b_vbo.release(); b_ibo.release()
        f32_first_times.append((t1 - t0) / 1e6)

    b_vbo = ctx.buffer(pos4.tobytes())
    b_ibo = ctx.buffer(f_u4.tobytes())
    vao = ctx.vertex_array(draw_prog, [(b_vbo, "4f", "in_pos")], index_buffer=b_ibo)
    cached_times = []
    batch = 32
    for _ in range(reps):
        qt = ctx.query(time=True)
        with qt:
            for _ in range(batch):
                vao.render(gl.TRIANGLES)
        ctx.finish()
        cached_times.append(qt.elapsed / 1e6 / batch)
    vao.release(); b_vbo.release(); b_ibo.release()
    draw_prog.release(); fbo.release()

    return {
        "asset": asset_name,
        "split": m.split,
        "vertices": n,
        "faces": len(f_u4),
        "raw_f32_vbo_B": pos4.nbytes + f_u4.nbytes,
        "mo_dll_comp_B": len(vb_blob) + len(ib_blob),
        "mo_cpp_decode_p50_ms": round(float(np.median(cpp_dec_times)), 4),
        "mo_cpp_first_draw_p50_ms": round(float(np.median(cpp_first_draw_times)), 4),
        "f32_upload_first_draw_p50_ms": round(float(np.median(f32_first_times)), 4),
        "f32_cached_draw_p50_ms": round(float(np.median(cached_times)), 5),
    }


def bench_streaming_working_set(
    ctx: gl.Context,
    mo: M.MeshOpt,
    asset_blobs: list[tuple[str, bytes]],
    rounds: int = 3,
) -> list[dict[str, Any]]:
    """Simulate streaming cache eviction / page-swap churn across multi-scale assets (10k -> 139k -> 944k)."""
    rows: list[dict[str, Any]] = []
    fbo = ctx.simple_framebuffer((512, 512))
    draw_prog = ctx.program(vertex_shader=G.DRAW_VERT, fragment_shader=G.DRAW_FRAG)
    shader = ctx.compute_shader(G.COMP_BOUNDED_MPARA_SHADER.replace("{wg}", "256"))
    fbo.use()

    prepared = []
    for name, blob in asset_blobs:
        prep = G.prepare_gpu_bounded_mpara_buffers(blob, mo)
        q_cpu, s_cpu, faces_cpu, _ = C.decode_ns12_stream(mo, blob)
        pos_ref = M.dequantize_q16(q_cpu, s_cpu)
        from mesh_ops import build_topology, deterministic_order
        n = prep["n_verts"]
        adj, et = build_topology(n, faces_cpu)
        order = deterministic_order(n, faces_cpu, adj, et, "gate_f")
        rank = np.empty(n, dtype=np.uint32)
        rank[order] = np.arange(n, dtype=np.uint32)
        faces_ord = np.ascontiguousarray(rank[faces_cpu], dtype=np.uint32)
        prepared.append((name, prep, G._ortho_mvp(pos_ref), faces_ord))

    for r in range(rounds):
        for name, prep, mvp, faces_ord in prepared:
            n = prep["n_verts"]
            t0 = time.perf_counter_ns()
            b_dir = ctx.buffer(prep["page_dir"].tobytes())
            b_words = ctx.buffer(prep["words"].tobytes())
            b_pos = ctx.buffer(reserve=n * 16)
            b_q16 = ctx.buffer(reserve=n * 16)
            b_ibo = ctx.buffer(faces_ord.tobytes())
            t_up = time.perf_counter_ns()

            b_dir.bind_to_storage_buffer(0); b_words.bind_to_storage_buffer(1)
            b_pos.bind_to_storage_buffer(2); b_q16.bind_to_storage_buffer(3)
            shader["u_low"].value = tuple(map(float, prep["scale"][:3]))
            shader["u_step"].value = tuple(map(float, prep["scale"][3:]))
            shader["u_num_pages"].value = int(prep["n_pages"])
            shader.run(prep["n_pages"])
            ctx.memory_barrier()
            vao = ctx.vertex_array(draw_prog, [(b_pos, "4f", "in_pos")], index_buffer=b_ibo)
            draw_prog["u_mvp"].write(mvp.tobytes())
            fbo.clear(0.0, 0.0, 0.0, 1.0)
            vao.render(gl.TRIANGLES)
            ctx.finish()
            t_end = time.perf_counter_ns()

            vao.release(); b_dir.release(); b_words.release(); b_pos.release(); b_q16.release(); b_ibo.release()
            smi = query_nvidia_smi()
            rows.append({
                "round": r, "asset": name, "vertices": n, "pages": prep["n_pages"],
                "upload_alloc_ms": round((t_up - t0) / 1e6, 3),
                "compute_plus_draw_ms": round((t_end - t_up) / 1e6, 3),
                "total_page_swap_ms": round((t_end - t0) / 1e6, 3),
                "vram_used_MiB": smi.get("vram_used_MiB", -1),
                "temp_C": smi.get("temp_C", -1),
            })

    shader.release(); draw_prog.release(); fbo.release()
    return rows


def run_stage_gpu(run_dir: Path, offline: bool = True) -> int:
    ctx = gl.create_standalone_context(require=430)
    info = G.verify_gl_context(ctx)
    smi0 = query_nvidia_smi()
    print(f"[GPU] Context: {info['renderer']} | {info['gl_version']} | VRAM free={smi0.get('vram_free_MiB')} MiB | temp={smi0.get('temp_C')}C", flush=True)

    mo = M.MeshOpt()
    runtime_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    cpu_vs_gpu_rows: list[dict[str, Any]] = []

    bench_assets = [
        "rock", "BoomBox", "Corset",
        "DamagedHelmet", "AntiqueCamera", "DragonAttenuation", "ABeautifulGame",
    ]
    stream_dir = run_dir / "streams"

    def get_blob(asset: str, tag: str, cid: int, ord_n: str, **kw) -> bytes:
        p = stream_dir / f"{asset}__{tag}.ns12"
        if p.exists():
            return p.read_bytes()
        m = A.load_asset(asset, offline=offline)
        blob = C.encode_ns12_stream(mo, m.pos, m.faces, cid, order_name=ord_n, outer_codec=N.OUTER_NONE, **kw)
        p.write_bytes(blob)
        return blob

    # 1. Pre-warm GPU compiler once so pipeline JIT doesn't pollute first asset measurement
    warm_blob = get_blob("rock", "aabb_raw_B64", C.CODEC_LOCAL_AABB_RAW, "raw", page_size=64)
    G.run_gpu_codec_benchmark(ctx, mo, "warmup_rock", warm_blob, "local_aabb_raw", workgroup_sizes=(256,), warmup=3, batch=8, reps=5)

    # 2. CPU vs Float32 vs GPU Compute sweep across 7 multi-scale assets (7.9k -> 944k V)
    for asset in bench_assets:
        m = A.load_asset(asset, offline=offline)
        n = len(m.pos)
        base_row = bench_cpu_meshopt_and_float32_baselines(ctx, mo, asset, m)
        cpu_vs_gpu_rows.append(base_row)
        print(
            f"[CPU/VBO] {asset:17s} V={n:7d} | mo_cpp={base_row['mo_cpp_decode_p50_ms']:.3f}ms "
            f"(1st={base_row['mo_cpp_first_draw_p50_ms']:.3f}ms) | f32_1st={base_row['f32_upload_first_draw_p50_ms']:.3f}ms "
            f"| cached_draw={base_row['f32_cached_draw_p50_ms']:.4f}ms",
            flush=True,
        )

        # WG sweep on dev + DragonAttenuation; wg=(128,256) on ABeautifulGame to save time cleanly
        wgs = (64, 128, 256) if n < 500_000 else (128, 256)
        b_aabb = get_blob(asset, "aabb_raw_B64", C.CODEC_LOCAL_AABB_RAW, "raw", page_size=64)
        s_rows, samp = G.run_gpu_codec_benchmark(ctx, mo, asset, b_aabb, "local_aabb_raw", workgroup_sizes=wgs)
        for r in s_rows:
            r["variant"] = "aabb_raw_B64"
            r["L_max"] = 1
        runtime_rows.extend(s_rows)
        sample_rows.extend(samp)

        # bounded_mpara_pages across L_max in {4, 8, 16} for smaller assets, L_max=8 for 944k ABeautifulGame
        l_list = (4, 8, 16) if n < 500_000 else (8,)
        for lmax in l_list:
            b_bmp = get_blob(
                asset, f"bmp_B256_L{lmax}", C.CODEC_BOUNDED_MPARA_PAGES, "gate_f",
                page_size=256, max_depth=lmax, subgroup_size=16,
            )
            wgs_bmp = (64, 128, 256) if (asset in ("rock", "Corset", "DragonAttenuation") and lmax == 8) else (256,)
            s_rows2, samp2 = G.run_gpu_codec_benchmark(ctx, mo, asset, b_bmp, "bounded_mpara_pages", workgroup_sizes=wgs_bmp)
            for r in s_rows2:
                r["variant"] = f"bmp_B256_L{lmax}"
                r["L_max"] = lmax
            runtime_rows.extend(s_rows2)
            sample_rows.extend(samp2)

        _save_csv(run_dir / "metrics/runtime.csv", runtime_rows)
        _save_csv(run_dir / "metrics/cpu_vs_gpu.csv", cpu_vs_gpu_rows)

    _save_csv(run_dir / "metrics/gpu_samples.csv", sample_rows)

    # 3. Working-set page-swap churn across Corset (11k) -> DragonAttenuation (139k) -> ABeautifulGame (944k)
    churn_blobs = [
        ("Corset", get_blob("Corset", "bmp_B256_L8", C.CODEC_BOUNDED_MPARA_PAGES, "gate_f", page_size=256, max_depth=8, subgroup_size=16)),
        ("DragonAttenuation", get_blob("DragonAttenuation", "bmp_B256_L8", C.CODEC_BOUNDED_MPARA_PAGES, "gate_f", page_size=256, max_depth=8, subgroup_size=16)),
        ("ABeautifulGame", get_blob("ABeautifulGame", "bmp_B256_L8", C.CODEC_BOUNDED_MPARA_PAGES, "gate_f", page_size=256, max_depth=8, subgroup_size=16)),
    ]
    churn_rows = bench_streaming_working_set(ctx, mo, churn_blobs, rounds=4)
    _save_csv(run_dir / "metrics/gpu_page_churn.csv", churn_rows)

    ctx.release()
    smi1 = query_nvidia_smi()
    print(f"[GPU] Finished! VRAM free={smi1.get('vram_free_MiB')} MiB | temp={smi1.get('temp_C')}C", flush=True)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    raise SystemExit(run_stage_gpu(Path(args.run), offline=args.offline))
