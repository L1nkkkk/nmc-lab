"""NSC 12 Neural Roles:
- N1: Conditional probability rANS entropy coding (static table, causal context table,
      cross-asset frozen MLP, per-asset fitted MLP) with exact fixed-point CDFs via constriction.
- N2: Offline mode/order selector (trained only when exhaustive headroom > 3%).
- N3: Local geometric residual predictor with explicit FP32 vs FP16 vs INT8 serialization audit.
- N4: Full static asset byte accounting (position + index + normals + UV0 + textures).
"""

from __future__ import annotations

import struct
import time
from pathlib import Path
from typing import Any

import constriction
import numpy as np
import torch
import torch.nn as nn

from nsc12_codecs import (
    CODEC_MESHOPT_V1,
    CODEC_MPARA_SG,
    pack_byte_planes,
    pack_subgroup_varint,
    predict_step,
    zigzag_decode_i64,
    zigzag_encode_u16,
)
from container import OUTER_NONE, OUTER_ZLIB6, OUTER_ZSTD, outer_compress
from mesh_ops import (
    MeshOpt,
    build_topology,
    canonical_faces,
    deterministic_order,
    precompute_causal_context,
    quantize_q16,
)


def extract_mpara_causal_dataset(
    pos: np.ndarray,
    faces: np.ndarray,
    mo: MeshOpt,
    order_name: str = "gate_f",
    island_reset: bool = True,
) -> dict[str, Any]:
    """Build strictly causal features and mpara Q16 residuals (decoded-F invariant)."""
    q, scale = quantize_q16(pos)
    n = len(q)
    f_u4 = np.ascontiguousarray(faces, dtype=np.uint32)
    ib = mo.encode_indices(f_u4, n)
    f_dec = mo.decode_indices(ib, len(f_u4))
    adj, et = build_topology(n, f_dec)
    order = deterministic_order(n, f_dec, adj, et, order_name)
    rank, parent, causal_nbrs, vert_paras = precompute_causal_context(n, f_dec, adj, et, order)

    zz = np.empty((n, 3), dtype="<u2")
    signed = np.empty((n, 3), dtype=np.int64)
    # Causal context features per (vertex t, axis ax):
    # [para_count/6, nbr_count/8, spread_axis, spread_max, diff_nbr_axis,
    #  prev_t_mag_axis/16, prev_t_mag_mean/16, nbr_mag_mean/16, is_root, axis_oh(3)] -> 12 dims
    feats = np.zeros((n, 3, 12), dtype=np.float32)
    mag_bins = np.zeros((n, 3), dtype=np.int32)

    for t in range(n):
        pred = predict_step(q, t, order, parent, causal_nbrs, vert_paras, island_reset=island_reset)
        err = q[order[t]].astype(np.int64) - pred
        z_t = zigzag_encode_u16(err)
        zz[t] = z_t
        signed[t] = zigzag_decode_i64(z_t)
        mag_bins[t] = [int(x).bit_length() for x in z_t.tolist()]

        paras = vert_paras[t]
        nbrs = causal_nbrs[t]
        p_cnt = min(len(paras), 6) / 6.0
        n_cnt = min(len(nbrs), 8) / 8.0
        if paras:
            cands = np.array(
                [
                    [min(65535, max(0, int(q[a, k]) + int(q[b, k]) - int(q[c_v, k]))) for k in range(3)]
                    for a, b, c_v in paras
                ],
                dtype=np.float32,
            )
            spread = (cands.max(0) - cands.min(0)) / 65535.0
            n_mean = q[nbrs].astype(np.float32).mean(0) if nbrs else pred.astype(np.float32)
            diff_nbr = np.abs(pred.astype(np.float32) - n_mean) / 65535.0
        else:
            spread = np.zeros(3, dtype=np.float32)
            diff_nbr = np.zeros(3, dtype=np.float32)

        prev_mags = mag_bins[t - 1] / 16.0 if t > 0 else np.zeros(3, dtype=np.float32)
        if nbrs:
            nbr_ranks = [int(rank[u]) for u in nbrs]
            nbr_mag_m = mag_bins[nbr_ranks].mean(0) / 16.0
        else:
            nbr_mag_m = np.zeros(3, dtype=np.float32)
        is_root = 1.0 if (not paras and not nbrs) else 0.0

        for ax in range(3):
            feats[t, ax, 0] = p_cnt
            feats[t, ax, 1] = n_cnt
            feats[t, ax, 2] = spread[ax]
            feats[t, ax, 3] = float(spread.max())
            feats[t, ax, 4] = diff_nbr[ax]
            feats[t, ax, 5] = prev_mags[ax]
            feats[t, ax, 6] = float(prev_mags.mean())
            feats[t, ax, 7] = nbr_mag_m[ax]
            feats[t, ax, 8] = is_root
            feats[t, ax, 9 + ax] = 1.0

    # Integer context bucket IDs for non-neural context table (causal only!)
    ctx_ids = np.zeros((n, 3), dtype=np.int32)
    for t in range(n):
        has_p = 1 if vert_paras[t] else 0
        sp_max = float(feats[t, 0, 3])
        sp_b = 0 if sp_max == 0 else (1 if sp_max < 0.002 else (2 if sp_max < 0.015 else 3))
        pm = float(feats[t, 0, 6]) * 16.0
        pm_b = 0 if pm < 2 else (1 if pm < 6 else (2 if pm < 10 else 3))
        for ax in range(3):
            # 2 * 4 * 4 = 32 contexts (pooled across axes to avoid sparse counts)
            ctx_ids[t, ax] = (has_p * 16) + (sp_b * 4) + pm_b

    return {
        "q": q, "scale": scale, "faces_dec": f_dec, "ib_bytes": len(ib),
        "order": order, "zz": zz, "signed": signed, "mag_bins": mag_bins,
        "feats": feats, "ctx_ids": ctx_ids,
    }


def _pack_bypass_bits(zz_flat: np.ndarray, mags_flat: np.ndarray) -> bytes:
    """Pack exact k-1 bypass bits for every symbol with mag >= 2."""
    chunks = []
    for k in range(2, 17):
        mask = mags_flat == k
        if np.any(mask):
            vals = (zz_flat[mask] - (1 << (k - 1))).astype(np.uint32)[:, None]
            shifts = np.arange(k - 1, dtype=np.uint32)[None, :]
            chunks.append(((vals >> shifts) & 1).astype(np.uint8).ravel())
    if not chunks:
        return b""
    # Wait: packing grouped by k is valid ONLY if we encode mags first, decode mags, then read k-specific bypass streams!
    # That is 100% causal and even faster (vectorized per k!) than bit-interleaved!
    return np.packbits(np.concatenate(chunks), bitorder="little").tobytes()


def _unpack_bypass_bits(bypass: bytes, mags_flat: np.ndarray) -> np.ndarray:
    zz_flat = np.zeros(len(mags_flat), dtype=np.uint16)
    zz_flat[mags_flat == 1] = 1
    total_bits = int(np.maximum(mags_flat - 1, 0).sum())
    if total_bits == 0:
        return zz_flat
    rb = np.unpackbits(np.frombuffer(bypass, dtype=np.uint8), bitorder="little")[:total_bits]
    off = 0
    for k in range(2, 17):
        mask = mags_flat == k
        cnt = int(mask.sum())
        if cnt:
            w = k - 1
            bits = rb[off : off + cnt * w].reshape(cnt, w).astype(np.uint32)
            off += cnt * w
            vals = (1 << w) + (bits @ (1 << np.arange(w, dtype=np.uint32)))
            zz_flat[mask] = vals.astype(np.uint16)
    assert off == total_bits
    return zz_flat


def _quantize_probs_12bit(probs: np.ndarray) -> np.ndarray:
    """Convert float probabilities (..., 17) into exact deterministic integer counts summing to 4096 (min 1)."""
    p = np.maximum(probs, 1e-6)
    p = p / p.sum(axis=-1, keepdims=True)
    total = 4096
    n_sym = p.shape[-1]
    counts = np.maximum(1, np.floor(p * (total - n_sym)).astype(np.int32))
    # Adjust largest bin to make sum == 4096 deterministically
    diff = total - counts.sum(axis=-1)
    if probs.ndim == 1:
        counts[int(np.argmax(counts))] += int(diff)
    else:
        argmax = np.argmax(counts, axis=-1)
        rows = np.arange(len(counts))
        counts[rows, argmax] += diff
    return counts


def rans_roundtrip_encode_decode(mags_flat: np.ndarray, zz_flat: np.ndarray, probs_per_sym: np.ndarray, table_bytes: int) -> dict[str, Any]:
    """Encode & decode mag_bins using constriction AnsCoder with deterministic quantized probabilities."""
    q_counts = _quantize_probs_12bit(probs_per_sym)
    q_probs = (q_counts.astype(np.float64) / 4096.0).astype(np.float64)

    # Ideal cross-entropy (for diagnostics only, never reported as compressed size!)
    idx = np.arange(len(mags_flat))
    ce_bits = float(-np.log2(q_probs[idx, mags_flat]).sum())
    bypass_bytes = _pack_bypass_bits(zz_flat, mags_flat)

    coder = constriction.stream.stack.AnsCoder()
    model_family = constriction.stream.model.Categorical(perfect=False)
    # Vectorized encode_reverse with per-symbol categorical probability array
    coder.encode_reverse(mags_flat.astype(np.int32), model_family, q_probs)
    comp_words = coder.get_compressed()
    ans_bytes = comp_words.tobytes()

    # Independent decode verification from compressed words + quantized probabilities
    dec = constriction.stream.stack.AnsCoder(np.frombuffer(ans_bytes, dtype=np.uint32))
    rec_mags = dec.decode(model_family, q_probs)
    assert np.array_equal(rec_mags, mags_flat), "rANS mag_bin roundtrip mismatch!"
    rec_zz = _unpack_bypass_bits(bypass_bytes, rec_mags)
    assert np.array_equal(rec_zz, zz_flat), "rANS bypass roundtrip mismatch!"

    total_payload_B = 36 + 4 + table_bytes + len(ans_bytes) + len(bypass_bytes)
    return {
        "ideal_ce_B": round(ce_bits / 8.0 + len(bypass_bytes) + 40, 1),
        "ans_stream_B": len(ans_bytes),
        "bypass_B": len(bypass_bytes),
        "table_or_weight_B": table_bytes,
        "total_pos_B": total_payload_B,
        "exact_q16": True,
    }


class MagMLP(nn.Module):
    def __init__(self, in_dim: int = 12, hidden: int = 16, n_classes: int = 17, layers: int = 1):
        super().__init__()
        blocks: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.ReLU()]
        for _ in range(layers - 1):
            blocks.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        blocks.append(nn.Linear(hidden, n_classes))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)


def serialize_and_reload_mlp(model: MagMLP, mu: np.ndarray, sd: np.ndarray, dtype: str = "f2") -> tuple[bytes, MagMLP, np.ndarray, np.ndarray]:
    """Serialize weights to fp16 or int8 + norm stats, then reload into a clean model (deployment exactness)."""
    buf = bytearray()
    buf.extend(mu.astype("<f4").tobytes())
    buf.extend(sd.astype("<f4").tobytes())
    hidden = model.net[0].out_features
    layers = (len(model.net) - 1) // 2
    buf.extend(struct.pack("<BB", hidden, layers))
    for p in model.parameters():
        arr = p.detach().cpu().numpy()
        if dtype == "f2":
            buf.extend(arr.astype("<f2").tobytes())
        elif dtype == "i8":
            sc = max(float(np.abs(arr).max()) / 127.0, 1e-8)
            q = np.rint(arr / sc).clip(-127, 127).astype("<i1")
            buf.extend(struct.pack("<f", sc) + q.tobytes())
        else:
            raise ValueError(dtype)

    raw = bytes(buf)
    d = len(mu)
    rec_mu = np.frombuffer(raw, "<f4", count=d, offset=0).copy()
    rec_sd = np.frombuffer(raw, "<f4", count=d, offset=4 * d).copy()
    rec_h, rec_l = struct.unpack_from("<BB", raw, 8 * d)
    off = 8 * d + 2
    rec_model = MagMLP(in_dim=d, hidden=rec_h, layers=rec_l)
    with torch.no_grad():
        for p in rec_model.parameters():
            cnt = p.numel()
            if dtype == "f2":
                arr = np.frombuffer(raw, "<f2", count=cnt, offset=off).astype(np.float32).reshape(tuple(p.shape))
                off += 2 * cnt
            else:
                (sc,) = struct.unpack_from("<f", raw, off)
                off += 4
                arr = np.frombuffer(raw, "<i1", count=cnt, offset=off).astype(np.float32).reshape(tuple(p.shape)) * sc
                off += cnt
            p.copy_(torch.from_numpy(arr))
    assert off == len(raw)
    return raw, rec_model, rec_mu, rec_sd


def train_mag_mlp(
    train_feats: np.ndarray,
    train_mags: np.ndarray,
    seed: int = 17,
    epochs: int = 40,
    batch_size: int = 4096,
    lr: float = 3e-3,
    hidden: int = 16,
    layers: int = 1,
    device: str = "cuda",
) -> tuple[MagMLP, np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    x = train_feats.reshape(-1, train_feats.shape[-1])
    y = train_mags.reshape(-1)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-5)
    xn = torch.from_numpy((x - mu) / sd).to(device)
    yn = torch.from_numpy(y.astype(np.int64)).to(device)

    model = MagMLP(in_dim=x.shape[1], hidden=hidden, layers=layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    n_samp = len(xn)
    for _ in range(epochs):
        perm = torch.randperm(n_samp, device=device)
        for i in range(0, n_samp, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xn[idx]), yn[idx])
            loss.backward()
            opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    return model.cpu(), mu, sd, time.perf_counter() - t0


def eval_n1_on_asset(
    data: dict[str, Any],
    frozen_model: MagMLP | None = None,
    frozen_mu: np.ndarray | None = None,
    frozen_sd: np.ndarray | None = None,
    frozen_wt_bytes: int = 0,
    seed: int = 17,
) -> list[dict[str, Any]]:
    """Compare N1 conditional rANS variants against static/context tables and SG16/meshopt."""
    mags = data["mag_bins"].reshape(-1)
    zz = data["zz"].reshape(-1)
    ctx_ids = data["ctx_ids"].reshape(-1)
    feats = data["feats"].reshape(-1, data["feats"].shape[-1])

    results = []

    # 1. Static histogram rANS (per-asset 17 uint16 counts = 34 B)
    hist = np.bincount(mags, minlength=17).astype(np.float64) + 0.5
    p_static = np.broadcast_to(hist / hist.sum(), (len(mags), 17))
    r_static = rans_roundtrip_encode_decode(mags, zz, p_static, table_bytes=34)
    results.append({"method": "N1_static_rans", **r_static})

    # 2. Handcrafted causal context table rANS (32 contexts x 17 uint8/uint16 counts -> quantized 12-bit = 816 B or laplace-bucketed)
    # Even tighter: store 32 contexts x 17 uint8 log-counts (544 B) -> exact reproducible probabilities
    ctx_probs = np.zeros((32, 17), dtype=np.float64)
    for c in range(32):
        sub = mags[ctx_ids == c]
        h = np.bincount(sub, minlength=17).astype(np.float64) + 0.5
        ctx_probs[c] = h / h.sum()
    p_ctx = ctx_probs[ctx_ids]
    r_ctx = rans_roundtrip_encode_decode(mags, zz, p_ctx, table_bytes=32 * 17 * 2)
    results.append({"method": "N1_causal_ctx_table_rans", **r_ctx})

    # 3. Cross-asset frozen MLP (deployed fp16 serialized model)
    if frozen_model is not None:
        with torch.no_grad():
            logits = frozen_model(torch.from_numpy((feats - frozen_mu) / frozen_sd)).numpy()
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
        r_cross = rans_roundtrip_encode_decode(mags, zz, probs, table_bytes=frozen_wt_bytes)
        results.append({"method": "N1_mlp_cross_frozen_rans", **r_cross})

    # 4. Per-asset fitted MLP (serialized fp16 weights explicitly paid!)
    m_pa, mu_pa, sd_pa, train_s = train_mag_mlp(data["feats"], data["mag_bins"], seed=seed, epochs=35, device="cuda")
    raw_wt, m_dep, mu_dep, sd_dep = serialize_and_reload_mlp(m_pa, mu_pa, sd_pa, dtype="f2")
    with torch.no_grad():
        logits = m_dep(torch.from_numpy((feats - mu_dep) / sd_dep)).numpy()
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
    r_pa = rans_roundtrip_encode_decode(mags, zz, probs, table_bytes=len(raw_wt))
    r_pa["train_s"] = round(train_s, 3)
    results.append({"method": f"N1_mlp_per_asset_rans_s{seed}", **r_pa})

    return results
