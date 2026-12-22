"""Real OpenGL 4.30 Compute Shader decoder for NSC 14 Surface displacement and PBR material maps.
Uses single-instruction unpackSnorm4x8() on int8-quantized latent grids in SSBOs, plus MLP weights.
Benchmarks real hardware GL_TIME_ELAPSED P50/P95 and verifies numeric equivalence against PyTorch.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import moderngl as gl
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec14
import mesh14
import network14


DISP_CS = """
#version 430 core
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer GeoLowBuf { uint geo_low[]; };
layout(std430, binding = 1) readonly buffer VertAttrBuf { float vert_feat[]; }; // stride 29: 27->23 feat + 2 uv + 1 group + 1 rad + 2 pad (use 32 floats)
layout(std430, binding = 2) readonly buffer WeightBuf { float w[]; };
layout(std430, binding = 3) writeonly buffer OutDeltaBuf { vec4 out_delta[]; };

uniform int u_num_verts;
uniform int u_coarse;
uniform int u_width;
uniform int u_off_w1;
uniform int u_off_b1;
uniform int u_off_w2;
uniform int u_off_b2;
uniform int u_off_w3;
uniform int u_off_b3;

vec4 sample_grid(int g, vec2 uv, int r) {
    vec2 xy = uv * float(r) - 0.5;
    vec2 fl = floor(xy);
    vec2 fr = xy - fl;
    int ix0 = ((int(fl.x) % r) + r) % r;
    int iy0 = ((int(fl.y) % r) + r) % r;
    int ix1 = (ix0 + 1) % r;
    int iy1 = (iy0 + 1) % r;
    int base = g * r * r;
    vec4 q00 = unpackSnorm4x8(geo_low[base + iy0 * r + ix0]);
    vec4 q10 = unpackSnorm4x8(geo_low[base + iy0 * r + ix1]);
    vec4 q01 = unpackSnorm4x8(geo_low[base + iy1 * r + ix0]);
    vec4 q11 = unpackSnorm4x8(geo_low[base + iy1 * r + ix1]);
    return mix(mix(q00, q10, fr.x), mix(q01, q11, fr.x), fr.y);
}

float silu(float x) {
    return x / (1.0 + exp(-x));
}

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (int(gid) >= u_num_verts) return;
    uint base_f = gid * 32u;
    vec2 uv = vec2(vert_feat[base_f + 23u], vert_feat[base_f + 24u]);
    int grp = int(vert_feat[base_f + 25u]);
    float rad = vert_feat[base_f + 26u];
    vec4 low = (grp >= 0) ? sample_grid(grp, uv, u_coarse) : vec4(0.0);

    float x_in[27];
    for (int i = 0; i < 23; ++i) x_in[i] = vert_feat[base_f + uint(i)];
    x_in[23] = low.x; x_in[24] = low.y; x_in[25] = low.z; x_in[26] = low.w;

    float h1[128];
    float h2[128];
    for (int j = 0; j < u_width; ++j) {
        float s = w[u_off_b1 + j];
        int row = u_off_w1 + j * 27;
        for (int i = 0; i < 27; ++i) s += w[row + i] * x_in[i];
        h1[j] = silu(s);
    }
    for (int j = 0; j < u_width; ++j) {
        float s = w[u_off_b2 + j];
        int row = u_off_w2 + j * u_width;
        for (int i = 0; i < u_width; ++i) s += w[row + i] * h1[i];
        h2[j] = silu(s);
    }
    vec3 d = vec3(0.0);
    for (int j = 0; j < 3; ++j) {
        float s = w[u_off_b3 + j];
        int row = u_off_w3 + j * u_width;
        for (int i = 0; i < u_width; ++i) s += w[row + i] * h2[i];
        d[j] = s;
    }
    float len = length(d);
    if (rad <= 0.0) d = vec3(0.0);
    else if (len > rad && len > 1e-8) d *= (rad / len);
    out_delta[gid] = vec4(d, rad);
}
"""


MAT_CS = """
#version 430 core
layout(local_size_x = 16, local_size_y = 16) in;

layout(std430, binding = 0) readonly buffer LowBuf { uint mat_low[]; };
layout(std430, binding = 1) readonly buffer DetBuf { uint mat_det[]; };
layout(std430, binding = 2) readonly buffer MatWeightBuf { float w[]; };
layout(rgba8, binding = 0) writeonly uniform image2D out_t0;
layout(rgba8, binding = 1) writeonly uniform image2D out_t1;

uniform int u_res;
uniform int u_group;
uniform int u_coarse;
uniform int u_fine;
uniform int u_width;
uniform int u_off_w1;
uniform int u_off_b1;
uniform int u_off_w2;
uniform int u_off_b2;

vec4 sample_low(int g, vec2 uv, int r) {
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

vec4 sample_det(int g, vec2 uv, int r) {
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

float silu(float x) {
    return x / (1.0 + exp(-x));
}

float sigmoid(float x) {
    return 1.0 / (1.0 + exp(-x));
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= u_res || px.y >= u_res) return;
    vec2 uv = (vec2(px) + 0.5) / float(u_res);
    vec4 f0 = sample_low(u_group, uv, u_coarse);
    vec4 f1 = sample_det(u_group, uv, u_fine);
    float x[8];
    x[0] = f0.x; x[1] = f0.y; x[2] = f0.z; x[3] = f0.w;
    x[4] = f1.x; x[5] = f1.y; x[6] = f1.z; x[7] = f1.w;

    float h[128];
    for (int j = 0; j < u_width; ++j) {
        float s = w[u_off_b1 + j];
        int row = u_off_w1 + j * 8;
        for (int i = 0; i < 8; ++i) s += w[row + i] * x[i];
        h[j] = silu(s);
    }
    float out8[8];
    for (int j = 0; j < 8; ++j) {
        float s = w[u_off_b2 + j];
        int row = u_off_w2 + j * u_width;
        for (int i = 0; i < u_width; ++i) s += w[row + i] * h[i];
        out8[j] = sigmoid(s);
    }
    // t0: (base_r, base_g, base_b, metallic), t1: (roughness, norm_x, norm_y, ao_or_spec)
    imageStore(out_t0, px, vec4(out8[0], out8[1], out8[2], out8[3]));
    imageStore(out_t1, px, vec4(out8[4], out8[5], out8[6], out8[7]));
}
"""


def _pack_i8_table(t: torch.Tensor) -> np.ndarray:
    q = np.rint(t.detach().cpu().numpy().clip(-1.0, 1.0) * 127.0).clip(-127, 127).astype(np.int8)
    return np.ascontiguousarray(q).view(np.uint32).ravel()


def _pack_mlp_weights(layers):
    vec = []
    offs = []
    cur = 0
    for mod in layers:
        if isinstance(mod, torch.nn.Linear):
            w = mod.weight.detach().cpu().float().numpy().ravel()
            b = mod.bias.detach().cpu().float().numpy().ravel()
            offs.append((cur, len(w)))
            vec.append(w)
            cur += len(w)
            offs.append((cur, len(b)))
            vec.append(b)
            cur += len(b)
    return np.concatenate(vec).astype(np.float32), offs


def gl_time_ms(ctx: gl.Context, fn, reps: int = 100):
    for _ in range(5):
        fn()
    ctx.finish()
    times = []
    for _ in range(reps):
        q = ctx.query(time=True)
        with q:
            fn()
        ctx.finish()
        times.append(q.elapsed / 1e6)  # nanoseconds -> ms
    return float(np.percentile(times, 50)), float(np.percentile(times, 95)), float(np.mean(times))


def benchmark_archive(n14_path: Path, mo_path: Path, reps: int = 100):
    mo = mesh14.MeshOpt(mo_path)
    meta, chunks = codec14.unpack(n14_path)
    net_cfg = meta["net"]
    groups = int(net_cfg["groups"])
    coarse = int(net_cfg["coarse"])
    fine = int(net_cfg["fine"])
    width = int(net_cfg["width"])
    res = int(meta["resolution"])
    mode = net_cfg["mode"]

    device = torch.device("cuda")
    net = network14.Surface.restore(net_cfg, chunks["net"], device)
    net.eval()

    base = mesh14.decode_base(chunks["base"], mo)
    _, cdata = mesh14.carrier(base, meta["mapping"], 2)
    n_verts = len(cdata["pos"])

    # Reference PyTorch outputs
    with torch.no_grad():
        uv_t = torch.from_numpy(cdata["uv"]).to(device)
        g_t = torch.from_numpy(cdata["group"]).to(device)
        f_t = torch.from_numpy(cdata["feat"]).to(device)
        rad_t = torch.from_numpy(cdata["radius"]).to(device).squeeze(-1)
        ref_d = net.displacement(uv_t, g_t, f_t).cpu().numpy()
        mag = np.linalg.norm(ref_d, axis=1)
        rad_np = cdata["radius"][:, 0]
        ref_d[rad_np <= 0] = 0
        mask = (rad_np > 0) & (mag > rad_np)
        ref_d[mask] *= (rad_np[mask, None] / mag[mask, None])
        ref_map0 = network14.bake(net, 0, res, device)

    # OpenGL 4.30 Compute Shader setup
    ctx = gl.create_standalone_context(require=430)
    disp_cs = ctx.compute_shader(DISP_CS)
    mat_cs = ctx.compute_shader(MAT_CS)

    # Geometry Compute Shader buffers
    geo_low_t = net.geo_low if hasattr(net, "geo_low") else net.low
    ssbo_geolow = ctx.buffer(_pack_i8_table(geo_low_t).tobytes())
    vbuf = np.zeros((n_verts, 32), dtype=np.float32)
    vbuf[:, :23] = cdata["feat"]
    vbuf[:, 23:25] = cdata["uv"]
    vbuf[:, 25] = cdata["group"].astype(np.float32)
    vbuf[:, 26] = cdata["radius"][:, 0]
    ssbo_vattr = ctx.buffer(vbuf.tobytes())
    w_geo, offs_geo = _pack_mlp_weights(net.geo)
    ssbo_wgeo = ctx.buffer(w_geo.tobytes())
    ssbo_outd = ctx.buffer(reserve=n_verts * 16)

    disp_cs["u_num_verts"].value = n_verts
    disp_cs["u_coarse"].value = coarse
    disp_cs["u_width"].value = width
    disp_cs["u_off_w1"].value = offs_geo[0][0]
    disp_cs["u_off_b1"].value = offs_geo[1][0]
    disp_cs["u_off_w2"].value = offs_geo[2][0]
    disp_cs["u_off_b2"].value = offs_geo[3][0]
    disp_cs["u_off_w3"].value = offs_geo[4][0]
    disp_cs["u_off_b3"].value = offs_geo[5][0]

    def run_disp():
        ssbo_geolow.bind_to_storage_buffer(0)
        ssbo_vattr.bind_to_storage_buffer(1)
        ssbo_wgeo.bind_to_storage_buffer(2)
        ssbo_outd.bind_to_storage_buffer(3)
        disp_cs.run((n_verts + 127) // 128, 1, 1)
        ctx.memory_barrier()

    d_p50, d_p95, d_mean = gl_time_ms(ctx, run_disp, reps=reps)
    cs_out_d = np.frombuffer(ssbo_outd.read(), dtype=np.float32).reshape(n_verts, 4)[:, :3]
    disp_mae = float(np.abs(cs_out_d - ref_d).mean())
    disp_max = float(np.abs(cs_out_d - ref_d).max())

    # Material Compute Shader buffers
    ssbo_matlow = ctx.buffer(_pack_i8_table(net.low).tobytes())
    ssbo_matdet = ctx.buffer(_pack_i8_table(net.detail).tobytes())
    w_mat, offs_mat = _pack_mlp_weights(net.mat)
    ssbo_wmat = ctx.buffer(w_mat.tobytes())
    tex0 = ctx.texture((res, res), 4, dtype="f1")
    tex1 = ctx.texture((res, res), 4, dtype="f1")

    mat_cs["u_res"].value = res
    mat_cs["u_coarse"].value = coarse
    mat_cs["u_fine"].value = fine
    mat_cs["u_width"].value = width
    mat_cs["u_off_w1"].value = offs_mat[0][0]
    mat_cs["u_off_b1"].value = offs_mat[1][0]
    mat_cs["u_off_w2"].value = offs_mat[2][0]
    mat_cs["u_off_b2"].value = offs_mat[3][0]

    def run_mat_all():
        ssbo_matlow.bind_to_storage_buffer(0)
        ssbo_matdet.bind_to_storage_buffer(1)
        ssbo_wmat.bind_to_storage_buffer(2)
        tex0.bind_to_image(0, read=False, write=True)
        tex1.bind_to_image(1, read=False, write=True)
        for g in range(groups):
            mat_cs["u_group"].value = g
            mat_cs.run((res + 15) // 16, (res + 15) // 16, 1)
        ctx.memory_barrier()

    def run_mat_one():
        ssbo_matlow.bind_to_storage_buffer(0)
        ssbo_matdet.bind_to_storage_buffer(1)
        ssbo_wmat.bind_to_storage_buffer(2)
        tex0.bind_to_image(0, read=False, write=True)
        tex1.bind_to_image(1, read=False, write=True)
        mat_cs["u_group"].value = 0
        mat_cs.run((res + 15) // 16, (res + 15) // 16, 1)
        ctx.memory_barrier()

    m1_p50, m1_p95, _ = gl_time_ms(ctx, run_mat_one, reps=min(reps, 50))
    mall_p50, mall_p95, _ = gl_time_ms(ctx, run_mat_all, reps=min(reps, 30))

    # Accuracy check on group 0
    mat_cs["u_group"].value = 0
    run_mat_one()
    ctx.finish()
    t0_u8 = np.frombuffer(tex0.read(), dtype=np.uint8).reshape(res, res, 4)
    t1_u8 = np.frombuffer(tex1.read(), dtype=np.uint8).reshape(res, res, 4)
    cs_map0 = np.concatenate((t0_u8, t1_u8), axis=-1)
    mat_u8_mae = float(np.abs(cs_map0.astype(np.float32) - ref_map0.astype(np.float32)).mean())

    vram_ssbo_B = (
        ssbo_geolow.size + ssbo_vattr.size + ssbo_wgeo.size + ssbo_outd.size +
        ssbo_matlow.size + ssbo_matdet.size + ssbo_wmat.size
    )
    ctx.release()

    return {
        "archive": n14_path.name,
        "res": res,
        "groups": groups,
        "n_verts_l2": n_verts,
        "disp_cs_p50_ms": d_p50,
        "disp_cs_p95_ms": d_p95,
        "disp_mae": disp_mae,
        "disp_max_err": disp_max,
        "mat_1grp_cs_p50_ms": m1_p50,
        "mat_1grp_cs_p95_ms": m1_p95,
        "mat_all_cs_p50_ms": mall_p50,
        "mat_all_cs_p95_ms": mall_p95,
        "mat_u8_mae_255": mat_u8_mae,
        "ssbo_vram_B": vram_ssbo_B,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archives", nargs="+", required=True)
    p.add_argument("--lib", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=100)
    args = p.parse_args()
    rows = []
    for a in args.archives:
        r = benchmark_archive(Path(a), Path(args.lib), reps=args.reps)
        print(r)
        rows.append(r)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
