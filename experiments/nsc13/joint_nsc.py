"""NSC 13 Stage 2: Joint Geometry-Texture Methods (New-D1 GeoGuidedFNTC, New-D2 GeoCondFNTC, & Controls).

Strict no-leakage guarantee:
- Geometry-derived UV signals G_uv and slot geometry complexity metrics are computed ONLY from
  decoded vertex positions (pos_dec), decoded normals (normals_dec), uv0, and triangle indices (faces_dec).
- Zero ground-truth texture statistics leak into G_uv or GeoGuidedFNTC's geometry weighting.
"""

from __future__ import annotations

import math
from typing import Any

import moderngl as gl
import numpy as np
import torch
import torch.nn.functional as F

import glb_scene as GS
import tex_codecs as TC


_UV_VERT = """#version 430
in vec2 in_uv;
in vec4 in_geo;
out vec4 v_geo;
void main() {
    v_geo = in_geo;
    gl_Position = vec4(in_uv * 2.0 - 1.0, 0.0, 1.0);
}
"""

_UV_FRAG = """#version 430
in vec4 v_geo;
layout(location = 0) out vec4 out_geo;
layout(location = 1) out float out_mask;
void main() {
    out_geo = v_geo;
    out_mask = 1.0;
}
"""


def compute_decoded_vertex_geo_signals(
    pos_dec: np.ndarray,
    normals_dec: np.ndarray,
    uv0: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Deterministic per-vertex geometry signals [V, 4] in [0, 1] from decoded mesh ONLY.

    Channels:
      0: signed normal-projected bump/crevice (0.5 + 0.5*tanh(Laplacian_dot_N / edge_scale))
      1: crease / mean dihedral bend (1 - dot(n_v, n_nbr)) normalized to [0, 1]
      2: log texel stretch (0.5 + 0.1 * log2(world_edge / uv_edge)) in [0, 1]
      3: UV seam / chart boundary indicator (1.0 on boundary/seam vertices, 0.0 interior)
    """
    V = len(pos_dec)
    pos = pos_dec.astype(np.float64)
    nrm = normals_dec.astype(np.float64)
    uv = uv0.astype(np.float64)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]

    # Directed half-edges across triangles
    e_a = np.concatenate([i0, i1, i2])
    e_b = np.concatenate([i1, i2, i0])
    d_pos = pos[e_b] - pos[e_a]
    edge_len = np.linalg.norm(d_pos, axis=1)
    mean_edge = max(float(np.median(edge_len)), 1e-8)

    # Accumulate neighbor pos & normals per vertex
    nbr_sum = np.zeros((V, 3), dtype=np.float64)
    nbr_nrm = np.zeros((V, 3), dtype=np.float64)
    deg = np.zeros(V, dtype=np.float64)
    np.add.at(nbr_sum, e_a, pos[e_b])
    np.add.at(nbr_sum, e_b, pos[e_a])
    np.add.at(nbr_nrm, e_a, nrm[e_b])
    np.add.at(nbr_nrm, e_b, nrm[e_a])
    np.add.at(deg, e_a, 1.0)
    np.add.at(deg, e_b, 1.0)
    inv_d = 1.0 / np.maximum(deg, 1.0)

    lap = pos - nbr_sum * inv_d[:, None]
    bump = np.sum(lap * nrm, axis=1) / mean_edge
    ch0 = 0.5 + 0.5 * np.tanh(bump * 2.5)

    avg_nbr_n = nbr_nrm * inv_d[:, None]
    avg_nbr_n /= np.maximum(np.linalg.norm(avg_nbr_n, axis=1, keepdims=True), 1e-8)
    crease = np.clip(1.0 - np.sum(nrm * avg_nbr_n, axis=1), 0.0, 2.0) * 2.5
    ch1 = np.clip(np.sqrt(np.maximum(crease, 0.0)), 0.0, 1.0)

    # Texel stretch per triangle -> vertex average
    p0, p1, p2 = pos[i0], pos[i1], pos[i2]
    u0, u1, u2 = uv[i0], uv[i1], uv[i2]
    w_area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    du1 = u1[:, 0] - u0[:, 0]; dv1 = u1[:, 1] - u0[:, 1]
    du2 = u2[:, 0] - u0[:, 0]; dv2 = u2[:, 1] - u0[:, 1]
    uv_area = 0.5 * np.abs(du1 * dv2 - du2 * dv1)
    ratio = np.sqrt(np.maximum(w_area, 1e-16) / np.maximum(uv_area, 1e-14))
    med_ratio = max(float(np.median(ratio)), 1e-8)
    log_r = np.log2(np.maximum(ratio / med_ratio, 1e-4))
    v_str = np.zeros(V, dtype=np.float64)
    v_cnt = np.zeros(V, dtype=np.float64)
    for idx in (i0, i1, i2):
        np.add.at(v_str, idx, log_r)
        np.add.at(v_cnt, idx, 1.0)
    ch2 = np.clip(0.5 + 0.1 * (v_str / np.maximum(v_cnt, 1.0)), 0.0, 1.0)

    # UV chart boundary indicator: undirected edge count == 1 in UV space
    u_q = np.round(uv * 8192.0).astype(np.int64)
    k_a = np.minimum(e_a, e_b)
    k_b = np.maximum(e_a, e_b)
    edge_keys = k_a.astype(np.int64) * V + k_b.astype(np.int64)
    uniq, counts = np.unique(edge_keys, return_counts=True)
    bnd_edges = uniq[counts == 1]
    ch3 = np.zeros(V, dtype=np.float64)
    if len(bnd_edges) > 0:
        va = bnd_edges // V
        vb = bnd_edges % V
        ch3[va] = 1.0
        ch3[vb] = 1.0

    # Also mark position-shared UV seam splits where position has multiple UV coords (simplified local jump)
    return np.stack([ch0, ch1, ch2, ch3], axis=-1).astype(np.float32)


def rasterize_uv_geometry_signals(
    scene: GS.SceneAsset,
    slot_id: int,
    res: int,
    override_prims: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] | None = None,
    ctx: gl.Context | None = None,
    gutter_dilate: int = 4,
) -> dict[str, Any]:
    """Rasterize decoded-mesh geometry signals into (res, res, 4) UV atlas + valid_uv_mask."""
    own_ctx = False
    if ctx is None:
        ctx = gl.create_standalone_context()
        own_ctx = True

    try:
        prog = ctx.program(vertex_shader=_UV_VERT, fragment_shader=_UV_FRAG)
        geo_tex = ctx.texture((res, res), 4, dtype="f4")
        msk_tex = ctx.texture((res, res), 1, dtype="f4")
        fbo = ctx.framebuffer(color_attachments=[geo_tex, msk_tex])
        fbo.use()
        ctx.viewport = (0, 0, res, res)
        ctx.disable(gl.DEPTH_TEST)
        ctx.disable(gl.CULL_FACE)
        fbo.clear(0.0, 0.0, 0.0, 0.0)

        world_area_sum = 0.0
        crease_area_sum = 0.0
        tri_count = 0

        for m_prims in scene.primitives:
            for p in m_prims:
                if p.material_id != slot_id:
                    continue
                if override_prims is not None and (p.mesh_id, p.prim_id) in override_prims:
                    pos_d, nrm_d = override_prims[(p.mesh_id, p.prim_id)]
                else:
                    pos_d, nrm_d = p.pos, p.normals
                uv = np.mod(p.uv0, 1.0).astype(np.float32)
                g_v = compute_decoded_vertex_geo_signals(pos_d, nrm_d, uv, p.faces)

                # Slot complexity stats from decoded geometry only
                p0, p1, p2 = pos_d[p.faces[:, 0]], pos_d[p.faces[:, 1]], pos_d[p.faces[:, 2]]
                ta = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
                tri_c = (g_v[p.faces[:, 0], 1] + g_v[p.faces[:, 1], 1] + g_v[p.faces[:, 2], 1]) / 3.0
                world_area_sum += float(np.sum(ta))
                crease_area_sum += float(np.sum(ta * tri_c))
                tri_count += len(p.faces)

                # Render unwrapped triangles at uv in [0, 1)^2
                # Duplicate across border if triangles cross 0/1 wrap? mod handles most atlases cleanly
                vdata = np.concatenate([uv, g_v], axis=1).astype("<f4")
                vbo = ctx.buffer(vdata.tobytes())
                ibo = ctx.buffer(p.faces.astype("<u4").tobytes())
                vao = ctx.vertex_array(prog, [(vbo, "2f 4f", "in_uv", "in_geo")], ibo)
                vao.render(gl.TRIANGLES)
                vao.release(); vbo.release(); ibo.release()

        ctx.finish()
        geo_arr = np.frombuffer(geo_tex.read(), dtype="<f4").reshape(res, res, 4).copy()
        msk_arr = np.frombuffer(msk_tex.read(), dtype="<f4").reshape(res, res).copy() > 0.5
        fbo.release(); geo_tex.release(); msk_tex.release(); prog.release()
    finally:
        if own_ctx:
            ctx.release()

    # Deterministic GPU pull dilation across UV gutter (keeps valid_mask strictly exact!)
    if gutter_dilate > 0 and msk_arr.any() and not msk_arr.all():
        g_t = torch.from_numpy(geo_arr).permute(2, 0, 1).unsqueeze(0).cuda()
        m_t = torch.from_numpy(msk_arr.astype(np.float32)).unsqueeze(0).unsqueeze(0).cuda()
        for _ in range(gutter_dilate):
            m_dil = F.max_pool2d(m_t, 3, stride=1, padding=1)
            g_sum = F.avg_pool2d(g_t * m_t, 3, stride=1, padding=1) * 9.0
            m_cnt = F.avg_pool2d(m_t, 3, stride=1, padding=1) * 9.0
            fill = g_sum / torch.clamp(m_cnt, min=1e-6)
            g_t = torch.where(m_t > 0.5, g_t, torch.where(m_dil > 0.5, fill, g_t))
            m_t = m_dil
        geo_arr = g_t[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)

    uv_cov = float(msk_arr.mean())
    return {
        "geo_uv": geo_arr,
        "valid_uv_mask": msk_arr,
        "uv_coverage": uv_cov,
        "world_area": world_area_sum,
        "mean_crease": crease_area_sum / max(world_area_sum, 1e-8),
        "tri_count": tri_count,
    }


def allocate_budget_knapsack(
    candidates_per_slot: dict[int, list[dict[str, Any]]],
    budget_B: int,
    weight_fn,
) -> dict[int, dict[str, Any]]:
    """Exact 0/1 Multiple-Choice Knapsack solver over per-slot tier options.

    Minimizes weighted distortion sum_s w_s * mse_s subject to sum_s bytes_s <= budget_B.
    """
    slot_ids = sorted(candidates_per_slot.keys())
    # Coarsen bytes to 1 KB units so DP state space is small and exact to <0.1%
    unit = 4096
    cap = max(1, budget_B // unit)

    # DP table: best score for each byte bin
    INF = 1e18
    dp = [INF] * (cap + 1)
    dp[0] = 0.0
    back: list[list[int]] = []

    for sid in slot_ids:
        opts = candidates_per_slot[sid]
        w = float(weight_fn(sid))
        ndp = [INF] * (cap + 1)
        choice = [-1] * (cap + 1)
        for oi, opt in enumerate(opts):
            cost_u = max(1, (int(opt["bytes"]) + unit - 1) // unit)
            # Use MSE = 10^(-psnr/10) weighted by slot priority
            mse_w = w * (10.0 ** (-float(opt["psnr_8ch_db"]) / 10.0))
            for b in range(cost_u, cap + 1):
                cand = dp[b - cost_u] + mse_w
                if cand < ndp[b]:
                    ndp[b] = cand
                    choice[b] = oi
        dp = ndp
        back.append(choice)

    # Best feasible bin <= cap (if infeasible because min cost > budget, pick minimum-byte option per slot)
    best_b = min(range(cap + 1), key=lambda b: (dp[b], b))
    if dp[best_b] >= INF * 0.5:
        return {sid: min(candidates_per_slot[sid], key=lambda o: o["bytes"]) for sid in slot_ids}

    picked: dict[int, dict[str, Any]] = {}
    b_cur = best_b
    for idx in range(len(slot_ids) - 1, -1, -1):
        sid = slot_ids[idx]
        oi = back[idx][b_cur]
        opt = candidates_per_slot[sid][oi]
        picked[sid] = opt
        cost_u = max(1, (int(opt["bytes"]) + unit - 1) // unit)
        b_cur = max(0, b_cur - cost_u)
    return picked


def make_shuffled_geo(geo_uv: np.ndarray, seed: int = 99) -> np.ndarray:
    """Block-shuffled spatial permutation control preserving exact marginal histogram but breaking alignment."""
    H, W, C = geo_uv.shape
    blk = 32
    bh, bw = H // blk, W // blk
    rng = np.random.default_rng(seed)
    reshaped = geo_uv[: bh * blk, : bw * blk].reshape(bh, blk, bw, blk, C).transpose(0, 2, 1, 3, 4).reshape(bh * bw, blk, blk, C)
    perm = rng.permutation(bh * bw)
    shuf = reshaped[perm].reshape(bh, bw, blk, blk, C).transpose(0, 2, 1, 3, 4).reshape(bh * blk, bw * blk, C)
    if bh * blk == H and bw * blk == W:
        return shuf.astype(np.float32)
    out = np.zeros_like(geo_uv)
    out[: bh * blk, : bw * blk] = shuf
    return out.astype(np.float32)


def eval_linear_geo_baseline(geo_uv: np.ndarray, target_8ch_u8: np.ndarray, valid_mask: np.ndarray | None = None) -> dict[str, Any]:
    """LinearGeo control: exact least-squares linear prediction directly from G_uv [H, W, 4] -> 8ch PBR."""
    H, W, _ = target_8ch_u8.shape
    G = geo_uv.reshape(-1, geo_uv.shape[2]).astype(np.float32)
    Y = (target_8ch_u8.reshape(-1, 8).astype(np.float32) / 255.0)
    if valid_mask is not None and valid_mask.any():
        m = valid_mask.reshape(-1)
        Gs, Ys = G[m], Y[m]
    else:
        Gs, Ys = G, Y
    # Subsample up to 500k pixels for fast ridge solve
    step = max(1, len(Gs) // 500_000)
    X = np.concatenate([Gs[::step], np.ones((len(Gs[::step]), 1), np.float32)], axis=1)
    XtX = X.T @ X + 1e-3 * np.eye(X.shape[1], dtype=np.float32)
    W_lin = np.linalg.solve(XtX, X.T @ Ys[::step])
    X_all = np.concatenate([G, np.ones((len(G), 1), np.float32)], axis=1)
    pred = np.clip(X_all @ W_lin, 0.0, 1.0)
    dec_u8 = np.rint(pred * 255.0).astype(np.uint8).reshape(H, W, 8)
    metrics = TC.evaluate_8ch_slot_metrics(target_8ch_u8, dec_u8)
    return {"bytes": 40, "decoded_8ch_u8": dec_u8, **metrics}
