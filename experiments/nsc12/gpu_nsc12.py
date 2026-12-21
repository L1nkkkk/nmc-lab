"""Windows native OpenGL 4.30 Compute GPU decoder & full pipeline timing on RTX 5060 Ti.

Decodes REAL compressed pages (local_aabb_raw and bounded-depth mpara_pages with SG16),
verifies bit-exact Q16 integer equality vs CPU, binds decoded VBO for real raster draw,
and separates disk, outer decompress, index decode, prep, upload, GPU kernel, and draw times.
"""

from __future__ import annotations

import struct
import time
from pathlib import Path
from typing import Any

import moderngl as gl
import numpy as np

from nsc12_codecs import (
    CODEC_BOUNDED_MPARA_PAGES,
    CODEC_LOCAL_AABB_RAW,
    CODEC_MESHOPT_V1,
    ORDER_NAMES,
    decode_ns12_stream,
    pack_local_aabb_blocks,
    pack_subgroup_varint,
    zigzag_encode_u16,
)
from container import (
    OUTER_NONE,
    PAGE_ENTRY,
    SEC_INDEX,
    SEC_PAGE_TABLE,
    SEC_POS,
    decode_index_section,
    outer_decompress,
    parse_ns12,
)
from mesh_ops import MeshOpt, dequantize_q16, quantize_q16


COMP_LOCAL_AABB_SHADER = """
#version 430 core
layout(local_size_x = {wg}) in;

// Page directory entry: [word_offset, v_start, v_count, pad]
layout(std430, binding = 0) readonly buffer PageDir { uint pageDir[]; };
layout(std430, binding = 1) readonly buffer BitStream { uint words[]; };
layout(std430, binding = 2) writeonly buffer OutPos { vec4 outPos[]; };
layout(std430, binding = 3) writeonly buffer OutQ16 { uvec4 outQ16[]; };

uniform vec3 u_low;
uniform vec3 u_step;
uniform uint u_num_pages;

uint read_bits(uint base_word, uint bit_off, uint count) {
    if (count == 0u) return 0u;
    uint w_idx = base_word + (bit_off >> 5u);
    uint b_in = bit_off & 31u;
    uint lo = words[w_idx] >> b_in;
    if (b_in + count > 32u) {
        lo |= words[w_idx + 1u] << (32u - b_in);
    }
    uint mask = (count == 32u) ? 0xFFFFFFFFu : ((1u << count) - 1u);
    return lo & mask;
}

void main() {
    uint pid = gl_WorkGroupID.x;
    if (pid >= u_num_pages) return;
    uint w0 = pageDir[pid * 4u + 0u];
    uint v_start = pageDir[pid * 4u + 1u];
    uint v_count = pageDir[pid * 4u + 2u];

    // Header: 6B lo (3*u16) + 2B bit_hdr = 2 uint32 words = 64 bits
    uint lo_x = read_bits(w0, 0u, 16u);
    uint lo_y = read_bits(w0, 16u, 16u);
    uint lo_z = read_bits(w0, 32u, 16u);
    uint hdr  = read_bits(w0, 48u, 16u);
    uint bx = hdr & 31u;
    uint by = (hdr >> 5u) & 31u;
    uint bz = (hdr >> 10u) & 31u;
    uint stride_bits = bx + by + bz;

    for (uint lt = gl_LocalInvocationID.x; lt < v_count; lt += {wg}u) {
        uint bit_off = 64u + lt * stride_bits;
        uint qx = lo_x + read_bits(w0, bit_off, bx);
        uint qy = lo_y + read_bits(w0, bit_off + bx, by);
        uint qz = lo_z + read_bits(w0, bit_off + bx + by, bz);
        uint gid = v_start + lt;
        outQ16[gid] = uvec4(qx, qy, qz, 0u);
        outPos[gid] = vec4(u_low + vec3(float(qx), float(qy), float(qz)) * u_step, 1.0);
    }
}
"""


COMP_BOUNDED_MPARA_SHADER = """
#version 430 core
layout(local_size_x = {wg}) in;

// Page directory entry: [word_offset, v_start, v_count, max_depth]
layout(std430, binding = 0) readonly buffer PageDir { uint pageDir[]; };
layout(std430, binding = 1) readonly buffer PageWords { uint words[]; };
layout(std430, binding = 2) writeonly buffer OutPos { vec4 outPos[]; };
layout(std430, binding = 3) writeonly buffer OutQ16 { uvec4 outQ16[]; };

uniform vec3 u_low;
uniform vec3 u_step;
uniform uint u_num_pages;

shared ivec3 s_q[256];
shared ivec3 s_err[256];
shared uint s_dep[256];
shared uint s_done[256];
shared ivec3 s_lo;
shared uint s_vcount;
shared uint s_maxdepth;
shared uint s_sg_base;

uint read_bits(uint base_word, uint bit_off, uint count) {
    if (count == 0u) return 0u;
    uint w_idx = base_word + (bit_off >> 5u);
    uint b_in = bit_off & 31u;
    uint lo = words[w_idx] >> b_in;
    if (b_in + count > 32u) {
        lo |= words[w_idx + 1u] << (32u - b_in);
    }
    uint mask = (count == 32u) ? 0xFFFFFFFFu : ((1u << count) - 1u);
    return lo & mask;
}

void main() {
    uint pid = gl_WorkGroupID.x;
    if (pid >= u_num_pages) return;
    uint w0 = pageDir[pid * 4u + 0u];
    uint v_start = pageDir[pid * 4u + 1u];
    uint v_count = pageDir[pid * 4u + 2u];
    uint max_d = pageDir[pid * 4u + 3u];

    if (gl_LocalInvocationID.x == 0u) {
        uint hw0 = words[w0];
        uint hw1 = words[w0 + 1u];
        s_lo = ivec3(int(hw0 & 0xFFFFu), int(hw0 >> 16u), int(hw1 & 0xFFFFu));
        s_vcount = v_count;
        s_maxdepth = max_d;
        // Layout inside page words:
        // [0..1]: lo(3*u16) + m(u16)
        // [2 .. 2+m-1]: dep[m] (u32 packed: mode | la<<8 | lb<<16 | lc<<24)
        // [2+m .. 2+m+nsg-1]: subgroup bit offsets relative to s_sg_base
        // [s_sg_base ..]: SG16 payload words
        uint n_sg = (v_count + 15u) >> 4u;
        s_sg_base = w0 + 2u + v_count + n_sg;
    }
    barrier();

    for (uint lt = gl_LocalInvocationID.x; lt < v_count; lt += {wg}u) {
        s_dep[lt] = words[w0 + 2u + lt];
        s_done[lt] = 0u;
        uint sg = lt >> 4u;
        uint in_sg = lt & 15u;
        uint sg_m = min(16u, v_count - (sg << 4u));
        uint sg_bit_off = words[w0 + 2u + v_count + sg];
        uint hdr = read_bits(s_sg_base, sg_bit_off, 16u);
        uint bx = hdr & 31u;
        uint by = (hdr >> 5u) & 31u;
        uint bz = (hdr >> 10u) & 31u;
        uint v_bit = sg_bit_off + 16u + in_sg * (bx + by + bz);
        uint zx = read_bits(s_sg_base, v_bit, bx);
        uint zy = read_bits(s_sg_base, v_bit + bx, by);
        uint zz = read_bits(s_sg_base, v_bit + bx + by, bz);
        s_err[lt] = ivec3(
            int(zx >> 1u) ^ -int(zx & 1u),
            int(zy >> 1u) ^ -int(zy & 1u),
            int(zz >> 1u) ^ -int(zz & 1u)
        );
    }
    barrier();

    for (uint wave = 0u; wave < s_maxdepth; ++wave) {
        for (uint lt = gl_LocalInvocationID.x; lt < v_count; lt += {wg}u) {
            if (s_done[lt] == 0u) {
                uint d = s_dep[lt];
                uint md = d & 0xFFu;
                uint la = (d >> 8u) & 0xFFu;
                uint lb = (d >> 16u) & 0xFFu;
                uint lc = (d >> 24u) & 0xFFu;
                bool ready = (md == 0u) || (md == 2u && s_done[la] != 0u) ||
                             (md == 1u && s_done[la] != 0u && s_done[lb] != 0u && s_done[lc] != 0u);
                if (ready) {
                    ivec3 pred = s_lo;
                    if (md == 1u) {
                        pred = clamp(s_q[la] + s_q[lb] - s_q[lc], ivec3(0), ivec3(65535));
                    } else if (md == 2u) {
                        pred = s_q[la];
                    }
                    s_q[lt] = (pred + s_err[lt]) & ivec3(65535);
                    s_done[lt] = 1u;
                }
            }
        }
        barrier();
        memoryBarrierShared();
    }

    for (uint lt = gl_LocalInvocationID.x; lt < v_count; lt += {wg}u) {
        uint gid = v_start + lt;
        ivec3 qv = s_q[lt];
        outQ16[gid] = uvec4(uint(qv.x), uint(qv.y), uint(qv.z), 0u);
        outPos[gid] = vec4(u_low + vec3(float(qv.x), float(qv.y), float(qv.z)) * u_step, 1.0);
    }
}
"""


DRAW_VERT = """
#version 430 core
in vec4 in_pos;
uniform mat4 u_mvp;
void main() {
    gl_Position = u_mvp * vec4(in_pos.xyz, 1.0);
}
"""

DRAW_FRAG = """
#version 430 core
out vec4 fragColor;
void main() {
    fragColor = vec4(0.2, 0.75, 0.65, 1.0);
}
"""


def _ortho_mvp(pos: np.ndarray) -> np.ndarray:
    lo = pos.min(0)
    hi = pos.max(0)
    ctr = 0.5 * (lo + hi)
    rad = max(float(np.linalg.norm(hi - lo)) * 0.55, 1e-6)
    s = 1.0 / rad
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = s; m[1, 1] = s; m[2, 2] = -s
    m[0, 3] = -ctr[0] * s; m[1, 3] = -ctr[1] * s; m[2, 3] = ctr[2] * s
    return m.T.copy()  # column-major for OpenGL


def prepare_gpu_local_aabb_buffers(blob: bytes, mo: MeshOpt) -> dict[str, Any]:
    """Extract real NS12 paged local_aabb_raw compressed bytes into GPU uint32 page buffer + directory."""
    hdr, secs = parse_ns12(blob)
    assert hdr["pos_codec"] == CODEC_LOCAL_AABB_RAW and hdr["outer_codec"] == OUTER_NONE
    n = hdr["n_verts"]
    n_pages = hdr["n_pages"]
    pt = secs[SEC_PAGE_TABLE]
    pos_buf = secs[SEC_POS][4:]

    page_dir = np.zeros((n_pages, 4), dtype=np.uint32)
    words_list = []
    word_cursor = 0
    for pid in range(n_pages):
        p_off, p_len, v0, vc, _md, _pf = PAGE_ENTRY.unpack_from(pt, pid * PAGE_ENTRY.size)
        raw_pg = pos_buf[p_off : p_off + p_len]
        pad = (-len(raw_pg)) & 3
        pg_u32 = np.frombuffer(raw_pg + b"\x00" * pad, dtype="<u4")
        page_dir[pid] = (word_cursor, v0, vc, 1)
        words_list.append(pg_u32)
        word_cursor += len(pg_u32)

    faces, _ = decode_index_section(mo, secs[SEC_INDEX])
    return {
        "n_verts": n,
        "n_pages": n_pages,
        "scale": hdr["scale"],
        "page_dir": np.ascontiguousarray(page_dir),
        "words": np.ascontiguousarray(np.concatenate(words_list)),
        "faces": np.ascontiguousarray(faces, dtype=np.uint32),
        "compressed_pos_B": len(pos_buf) + len(pt),
    }


def prepare_gpu_bounded_mpara_buffers(blob: bytes, mo: MeshOpt) -> dict[str, Any]:
    """Repack each NS12 bounded_mpara page's already-compressed dep+SG16 payload into 32-bit aligned GPU words.
    Computes the paid SG16 subgroup bit-offset table (4 B per 16 vertices) for parallel subgroup decode.
    """
    hdr, secs = parse_ns12(blob)
    assert hdr["pos_codec"] == CODEC_BOUNDED_MPARA_PAGES and hdr["outer_codec"] == OUTER_NONE
    n = hdr["n_verts"]
    n_pages = hdr["n_pages"]
    pt = secs[SEC_PAGE_TABLE]
    pos_buf = secs[SEC_POS][4:]

    page_dir = np.zeros((n_pages, 4), dtype=np.uint32)
    words_list = []
    word_cursor = 0
    sg_dir_overhead_B = 0
    for pid in range(n_pages):
        p_off, p_len, v0, vc, max_d, _pf = PAGE_ENTRY.unpack_from(pt, pid * PAGE_ENTRY.size)
        pg_raw = pos_buf[p_off : p_off + p_len]
        # pg_raw = 6B lo + 2B m + 4*m B dep_arr + SG16 payload
        m = vc
        hdr_words = np.frombuffer(pg_raw[:8], dtype="<u4")
        dep_words = np.frombuffer(pg_raw[8 : 8 + 4 * m], dtype="<u4")
        sg_bytes = pg_raw[8 + 4 * m :]
        # Compute subgroup bit offsets from SG16 headers inside sg_bytes
        sg_offs = []
        bit_cur = 0
        byte_cur = 0
        for i in range(0, m, 16):
            sg_m = min(16, m - i)
            sg_offs.append(bit_cur)
            (bh,) = struct.unpack_from("<H", sg_bytes, byte_cur)
            bits = [(bh >> (5 * ax)) & 31 for ax in range(3)]
            nbytes = (sum(bits) * sg_m + 7) // 8
            step_bytes = 2 + nbytes
            byte_cur += step_bytes
            bit_cur += step_bytes * 8
        assert byte_cur == len(sg_bytes)
        sg_offs_arr = np.array(sg_offs, dtype="<u4")
        sg_dir_overhead_B += sg_offs_arr.nbytes
        pad = (-len(sg_bytes)) & 3
        sg_words = np.frombuffer(sg_bytes + b"\x00" * pad, dtype="<u4")
        pg_u32 = np.concatenate([hdr_words, dep_words, sg_offs_arr, sg_words])
        page_dir[pid] = (word_cursor, v0, vc, max_d)
        words_list.append(pg_u32)
        word_cursor += len(pg_u32)

    faces, _ = decode_index_section(mo, secs[SEC_INDEX])
    return {
        "n_verts": n,
        "n_pages": n_pages,
        "scale": hdr["scale"],
        "page_dir": np.ascontiguousarray(page_dir),
        "words": np.ascontiguousarray(np.concatenate(words_list)),
        "faces": np.ascontiguousarray(faces, dtype=np.uint32),
        "compressed_pos_B": len(pos_buf) + len(pt) + sg_dir_overhead_B,
        "sg_dir_B": sg_dir_overhead_B,
    }


def verify_gl_context(ctx: gl.Context) -> dict[str, Any]:
    name = ctx.info["GL_RENDERER"]
    vendor = ctx.info["GL_VENDOR"]
    is_nv = "nvidia" in (vendor + " " + name).lower()
    if not is_nv:
        raise RuntimeError(f"Expected NVIDIA OpenGL context, got {vendor} / {name}")
    return {"vendor": vendor, "renderer": name, "gl_version": ctx.info["GL_VERSION"]}


def run_gpu_codec_benchmark(
    ctx: gl.Context,
    mo: MeshOpt,
    asset_name: str,
    blob: bytes,
    kind: str,
    workgroup_sizes: tuple[int, ...] = (64, 128, 256),
    warmup: int = 10,
    batch: int = 32,
    reps: int = 51,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run bit-exact GPU Q16 validation, workgroup timing sweep, and full pipeline draw breakdown."""
    t_dec0 = time.perf_counter_ns()
    q_cpu, s_cpu, faces_cpu, hdr = decode_ns12_stream(mo, blob)
    cpu_decode_ms = (time.perf_counter_ns() - t_dec0) / 1e6
    pos_ref = dequantize_q16(q_cpu, s_cpu)

    t_prep0 = time.perf_counter_ns()
    if kind == "local_aabb_raw":
        prep = prepare_gpu_local_aabb_buffers(blob, mo)
        src_tpl = COMP_LOCAL_AABB_SHADER
        ord_id = parse_ns12(blob)[1][SEC_POS][0]
    elif kind == "bounded_mpara_pages":
        prep = prepare_gpu_bounded_mpara_buffers(blob, mo)
        src_tpl = COMP_BOUNDED_MPARA_SHADER
        ord_id = parse_ns12(blob)[1][SEC_POS][0]
    else:
        raise ValueError(kind)
    prep_ms = (time.perf_counter_ns() - t_prep0) / 1e6

    # Derive order on CPU so we can verify decoded Q16 against q_cpu[order]
    from mesh_ops import build_topology, deterministic_order
    ord_name = ORDER_NAMES[ord_id]
    n = prep["n_verts"]
    if ord_name in ("raw", "bfs_f", "gate_f"):
        adj, et = build_topology(n, faces_cpu)
        order = deterministic_order(n, faces_cpu, adj, et, ord_name)
    elif ord_name == "fetch":
        order = mo.fetch_order(faces_cpu, n)
    elif ord_name == "cache_then_fetch":
        order = mo.cache_then_fetch_order(faces_cpu, n)
    else:
        raise ValueError(ord_name)

    q_expected_ordered = q_cpu[order]
    rank = np.empty(n, dtype=np.uint32)
    rank[order] = np.arange(n, dtype=np.uint32)
    faces_ordered = np.ascontiguousarray(rank[faces_cpu], dtype=np.uint32)

    # Setup draw pipeline (offscreen 512x512 FBO)
    fbo = ctx.simple_framebuffer((512, 512))
    draw_prog = ctx.program(vertex_shader=DRAW_VERT, fragment_shader=DRAW_FRAG)
    draw_prog["u_mvp"].write(_ortho_mvp(pos_ref).tobytes())

    summary_rows = []
    sample_rows = []

    for wg in workgroup_sizes:
        shader = ctx.compute_shader(src_tpl.replace("{wg}", str(wg)))
        shader["u_low"].value = tuple(map(float, prep["scale"][:3]))
        shader["u_step"].value = tuple(map(float, prep["scale"][3:]))
        shader["u_num_pages"].value = int(prep["n_pages"])

        # Measure first-drawable cold sequence (alloc + upload + compute + barrier + VAO draw)
        t_up0 = time.perf_counter_ns()
        b_dir = ctx.buffer(prep["page_dir"].tobytes())
        b_words = ctx.buffer(prep["words"].tobytes())
        b_pos = ctx.buffer(reserve=n * 16)
        b_q16 = ctx.buffer(reserve=n * 16)
        b_ibo = ctx.buffer(faces_ordered.tobytes())
        vao = ctx.vertex_array(draw_prog, [(b_pos, "4f", "in_pos")], index_buffer=b_ibo)
        ctx.finish()
        upload_ms = (time.perf_counter_ns() - t_up0) / 1e6

        b_dir.bind_to_storage_buffer(0)
        b_words.bind_to_storage_buffer(1)
        b_pos.bind_to_storage_buffer(2)
        b_q16.bind_to_storage_buffer(3)

        # Validate exact Q16 on GPU via readback
        shader.run(prep["n_pages"])
        ctx.memory_barrier()
        ctx.finish()
        q_gpu = np.frombuffer(b_q16.read(), dtype="<u4").reshape(n, 4)[:, :3].astype("<u2")
        mismatches = int(np.any(q_gpu != q_expected_ordered, axis=1).sum())
        if mismatches != 0:
            idx_err = int(np.flatnonzero(np.any(q_gpu != q_expected_ordered, axis=1))[0])
            raise RuntimeError(
                f"GPU Q16 MISMATCH {asset_name} {kind} wg={wg}: {mismatches} bad verts, "
                f"first at t={idx_err}: gpu={q_gpu[idx_err].tolist()} exp={q_expected_ordered[idx_err].tolist()}"
            )

        # Measure First-Drawable (alloc + upload + dispatch + draw) with fresh buffers
        fbo.use()
        t_first0 = time.perf_counter_ns()
        b_dir_f = ctx.buffer(prep["page_dir"].tobytes())
        b_words_f = ctx.buffer(prep["words"].tobytes())
        b_pos_f = ctx.buffer(reserve=n * 16)
        b_q16_f = ctx.buffer(reserve=n * 16)
        b_dir_f.bind_to_storage_buffer(0); b_words_f.bind_to_storage_buffer(1)
        b_pos_f.bind_to_storage_buffer(2); b_q16_f.bind_to_storage_buffer(3)
        shader.run(prep["n_pages"])
        ctx.memory_barrier()
        vao_f = ctx.vertex_array(draw_prog, [(b_pos_f, "4f", "in_pos")], index_buffer=b_ibo)
        fbo.clear(0.0, 0.0, 0.0, 1.0)
        vao_f.render(gl.TRIANGLES)
        ctx.finish()
        first_draw_ms = (time.perf_counter_ns() - t_first0) / 1e6
        vao_f.release(); b_dir_f.release(); b_words_f.release(); b_pos_f.release(); b_q16_f.release()

        # Bind resident buffers back and measure Kernel P50/P95 + Cached Draw P50/P95
        b_dir.bind_to_storage_buffer(0); b_words.bind_to_storage_buffer(1)
        b_pos.bind_to_storage_buffer(2); b_q16.bind_to_storage_buffer(3)
        for _ in range(warmup):
            shader.run(prep["n_pages"])
            ctx.memory_barrier()
        ctx.finish()

        k_times = []
        d_times = []
        for rep in range(reps):
            q_timer = ctx.query(time=True)
            t0 = time.perf_counter_ns()
            with q_timer:
                for _ in range(batch):
                    shader.run(prep["n_pages"])
                    ctx.memory_barrier()
            ctx.finish()
            wall_ms = (time.perf_counter_ns() - t0) / 1e6
            ns = q_timer.elapsed
            if ns <= 0 or ns == 4294967295:
                raise RuntimeError(f"Invalid GL_TIME_ELAPSED: {ns}")
            ms_per = ns / 1e6 / batch
            k_times.append(ms_per)
            sample_rows.append({
                "asset": asset_name, "kind": kind, "wg": wg, "rep": rep,
                "gpu_kernel_ms": ms_per, "batch_wall_ms": wall_ms,
            })

            # Measure cached VBO draw (batch=32 draws)
            d_timer = ctx.query(time=True)
            with d_timer:
                for _ in range(batch):
                    vao.render(gl.TRIANGLES)
            ctx.finish()
            d_times.append(d_timer.elapsed / 1e6 / batch)

        p50 = float(np.median(k_times))
        p95 = float(np.percentile(k_times, 95))
        dp50 = float(np.median(d_times))
        in_bytes = prep["page_dir"].nbytes + prep["words"].nbytes
        out_bytes = n * 16
        eff_gbps = ((in_bytes + out_bytes) / 1e9) / (p50 / 1e3) if p50 > 0 else 0.0

        summary_rows.append({
            "asset": asset_name, "kind": kind, "wg": wg, "vertices": n, "pages": prep["n_pages"],
            "file_B": len(blob), "gpu_input_B": in_bytes, "gpu_out_vbo_B": out_bytes,
            "q16_mismatches": mismatches,
            "cpu_decode_py_ms": round(cpu_decode_ms, 3),
            "prep_ms": round(prep_ms, 3),
            "upload_ms": round(upload_ms, 3),
            "first_draw_ms": round(first_draw_ms, 3),
            "gpu_kernel_p50_ms": round(p50, 5),
            "gpu_kernel_p95_ms": round(p95, 5),
            "cached_draw_p50_ms": round(dp50, 5),
            "verts_per_sec_M": round((n / 1e6) / (p50 / 1e3), 2) if p50 > 0 else 0.0,
            "eff_bandwidth_GBps": round(eff_gbps, 2),
        })
        print(
            f"GPU {asset_name:16s} {kind:19s} wg={wg:3d} | exact=0err | "
            f"kern={p50:.4f}/{p95:.4f}ms ({summary_rows[-1]['verts_per_sec_M']:.1f}Mv/s) | "
            f"first_draw={first_draw_ms:.2f}ms | cached_draw={dp50:.4f}ms",
            flush=True,
        )

        vao.release(); b_dir.release(); b_words.release(); b_pos.release(); b_q16.release(); b_ibo.release()
        shader.release()

    draw_prog.release()
    fbo.release()
    return summary_rows, sample_rows
