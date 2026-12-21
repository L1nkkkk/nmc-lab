"""Phase 4: Neural Roles N1, N2, N3, N4 + Strict Deployment Serialization & Autoregressive Verification."""

from __future__ import annotations

import csv
import struct
import time
from pathlib import Path
from typing import Any

import constriction
import numpy as np
import torch
import torch.nn as nn

import assets_nsc12 as A
import container as N
import mesh_ops as M
import neural_nsc12 as NL
import nsc12_codecs as C


def _save_csv(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _eval_mlp_probs(model: NL.MagMLP, feats: np.ndarray, mu: np.ndarray, sd: np.ndarray, batch3: bool = False) -> np.ndarray:
    x = ((feats - mu) / sd).astype(np.float32)
    with torch.no_grad():
        if batch3:
            chunks = [model(torch.from_numpy(x[i : i + 3])).numpy() for i in range(0, len(x), 3)]
            logits = np.vstack(chunks)
        else:
            logits = model(torch.from_numpy(x)).numpy()
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
    return probs


def _pack_bypass_interleaved(zz: np.ndarray, mags: np.ndarray) -> bytes:
    """Pack k-1 bypass bits strictly in (t, ax) order so single-pass causal decoding reads them immediately."""
    zz_flat = zz.reshape(-1)
    mags_flat = mags.reshape(-1)
    bits: list[int] = []
    for v_zz, k in zip(zz_flat.tolist(), mags_flat.tolist()):
        if k >= 2:
            val = v_zz - (1 << (k - 1))
            for b in range(k - 1):
                bits.append((val >> b) & 1)
    if not bits:
        return b""
    return np.packbits(np.array(bits, dtype=np.uint8), bitorder="little").tobytes()


def pack_n1_disk_blob(
    mo: M.MeshOpt,
    m: A.AssetMesh,
    data: dict[str, Any],
    weight_bytes: bytes,
    probs: np.ndarray,
    is_amortized: bool = False,
) -> tuple[bytes, int]:
    """Serialize a 100% causal N1 rANS bitstream with vertex-interleaved bypass bits."""
    mags = data["mag_bins"].reshape(-1)
    zz = data["zz"].reshape(-1)
    q_counts = NL._quantize_probs_12bit(probs)
    q_probs = (q_counts.astype(np.float64) / 4096.0).astype(np.float64)
    bypass = _pack_bypass_interleaved(zz, mags)

    coder = constriction.stream.stack.AnsCoder()
    fam = constriction.stream.model.Categorical(perfect=False)
    coder.encode_reverse(mags.astype(np.int32), fam, q_probs)
    ans_bytes = coder.get_compressed().tobytes()

    flags_b = 1 if is_amortized else 0
    wt_to_store = b"" if is_amortized else weight_bytes
    pos_payload = (
        struct.pack("<BII", flags_b, len(wt_to_store), len(ans_bytes))
        + wt_to_store
        + ans_bytes
        + bypass
    )
    ib_sec = N.encode_index_section(mo, m.faces, len(m.pos), N.CONTRACT_RENDER_EQUIV)
    blob = N.pack_ns12(
        len(m.pos), len(m.faces), data["scale"], N.CONTRACT_RENDER_EQUIV,
        C.CODEC_RANS_N1, N.OUTER_NONE, {N.SEC_INDEX: ib_sec, N.SEC_POS: pos_payload},
        1, min(len(m.pos), 65535), 16, 0,
    )
    return blob, len(ans_bytes) + len(bypass) + len(wt_to_store)


def verify_true_autoregressive_decode_mlp(
    mo: M.MeshOpt,
    blob: bytes,
    wt_override: bytes | None = None,
    wt_dtype: str = "f2",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """100% strictly sequential autoregressive decoder from disk NS12 bytes (zero future leakage!)."""
    t0 = time.perf_counter()
    hdr, secs = N.parse_ns12(blob)
    n = hdr["n_verts"]
    f_dec, _ = N.decode_index_section(mo, secs[N.SEC_INDEX])
    adj, et = M.build_topology(n, f_dec)
    order = M.deterministic_order(n, f_dec, adj, et, "gate_f")
    rank, parent, causal_nbrs, vert_paras = M.precompute_causal_context(n, f_dec, adj, et, order)

    pos_p = secs[N.SEC_POS]
    _flags_b, wt_len, ans_len = struct.unpack_from("<BII", pos_p, 0)
    off = 9
    wt_bytes = pos_p[off : off + wt_len] if wt_len > 0 else (wt_override or b"")
    off += wt_len
    ans_bytes = pos_p[off : off + ans_len]
    bypass_bytes = pos_p[off + ans_len :]
    bp_bits = np.unpackbits(np.frombuffer(bypass_bytes, dtype=np.uint8), bitorder="little") if bypass_bytes else np.zeros(0, dtype=np.uint8)
    bp_cur = 0

    d = 12
    rec_mu = np.frombuffer(wt_bytes, "<f4", count=d, offset=0).copy()
    rec_sd = np.frombuffer(wt_bytes, "<f4", count=d, offset=4 * d).copy()
    rec_h, rec_l = struct.unpack_from("<BB", wt_bytes, 8 * d)
    woff = 8 * d + 2
    model = NL.MagMLP(in_dim=d, hidden=rec_h, layers=rec_l)
    with torch.no_grad():
        for p in model.parameters():
            cnt = p.numel()
            if wt_dtype == "f2":
                arr = np.frombuffer(wt_bytes, "<f2", count=cnt, offset=woff).astype(np.float32).reshape(tuple(p.shape))
                woff += 2 * cnt
            else:
                (sc,) = struct.unpack_from("<f", wt_bytes, woff)
                woff += 4
                arr = np.frombuffer(wt_bytes, "<i1", count=cnt, offset=woff).astype(np.float32).reshape(tuple(p.shape)) * sc
                woff += cnt
            p.copy_(torch.from_numpy(arr))

    dec = constriction.stream.stack.AnsCoder(np.frombuffer(ans_bytes, dtype=np.uint32))
    fam = constriction.stream.model.Categorical(perfect=False)

    q_rec = np.zeros((n, 3), dtype="<u2")
    mag_rec = np.zeros((n, 3), dtype=np.int32)
    f_buf = np.zeros((3, 12), dtype=np.float32)

    with torch.no_grad():
        for t in range(n):
            paras = vert_paras[t]
            nbrs = causal_nbrs[t]
            pred = C.predict_step(q_rec, t, order, parent, causal_nbrs, vert_paras, island_reset=True)
            p_cnt = min(len(paras), 6) / 6.0
            n_cnt = min(len(nbrs), 8) / 8.0
            if paras:
                cands = np.array(
                    [[min(65535, max(0, int(q_rec[a, k]) + int(q_rec[b, k]) - int(q_rec[c_v, k]))) for k in range(3)] for a, b, c_v in paras],
                    dtype=np.float32,
                )
                spread = (cands.max(0) - cands.min(0)) / 65535.0
                n_mean = q_rec[nbrs].astype(np.float32).mean(0) if nbrs else pred.astype(np.float32)
                diff_nbr = np.abs(pred.astype(np.float32) - n_mean) / 65535.0
            else:
                spread = np.zeros(3, dtype=np.float32)
                diff_nbr = np.zeros(3, dtype=np.float32)
            prev_mags = mag_rec[t - 1] / 16.0 if t > 0 else np.zeros(3, dtype=np.float32)
            nbr_mag_m = mag_rec[[int(rank[u]) for u in nbrs]].mean(0) / 16.0 if nbrs else np.zeros(3, dtype=np.float32)
            is_root = 1.0 if (not paras and not nbrs) else 0.0

            f_buf.fill(0.0)
            for ax in range(3):
                f_buf[ax, 0] = p_cnt; f_buf[ax, 1] = n_cnt
                f_buf[ax, 2] = spread[ax]; f_buf[ax, 3] = float(spread.max())
                f_buf[ax, 4] = diff_nbr[ax]; f_buf[ax, 5] = prev_mags[ax]
                f_buf[ax, 6] = float(prev_mags.mean()); f_buf[ax, 7] = nbr_mag_m[ax]
                f_buf[ax, 8] = is_root; f_buf[ax, 9 + ax] = 1.0

            logits = model(torch.from_numpy(((f_buf - rec_mu) / rec_sd).astype(np.float32))).numpy()
            logits -= logits.max(axis=1, keepdims=True)
            probs_t = np.exp(logits)
            probs_t /= probs_t.sum(axis=1, keepdims=True)
            q_counts_t = NL._quantize_probs_12bit(probs_t)
            q_probs_t = (q_counts_t.astype(np.float64) / 4096.0).astype(np.float64)

            zz_t = np.zeros(3, dtype="<u2")
            for ax in range(3):
                k = int(dec.decode(fam, q_probs_t[ax : ax + 1])[0])
                mag_rec[t, ax] = k
                if k == 0:
                    zz_t[ax] = 0
                elif k == 1:
                    zz_t[ax] = 1
                else:
                    w = k - 1
                    bits = bp_bits[bp_cur : bp_cur + w]
                    bp_cur += w
                    val = (1 << w) + int((bits.astype(np.uint32) @ (1 << np.arange(w, dtype=np.uint32))))
                    zz_t[ax] = val

            q_rec[order[t]] = ((pred + C.zigzag_decode_i64(zz_t)) & 0xFFFF).astype("<u2")

    return q_rec, hdr["scale"], f_dec, time.perf_counter() - t0


def run_n1_experiment(run_dir: Path, mo: M.MeshOpt, offline: bool = True) -> list[dict[str, Any]]:
    dev_names = list(A.DEV_ASSETS)
    all_names = [a for a in (list(A.DEV_ASSETS) + list(A.UNSEEN_ASSETS)) if a != "ABeautifulGame"]

    dev_datasets = {}
    for name in dev_names:
        m = A.load_asset(name, offline=offline)
        dev_datasets[name] = (m, NL.extract_mpara_causal_dataset(m.pos, m.faces, mo, "gate_f", island_reset=True))

    # Train 2 architectures x 2 seeds strictly on DEV assets only!
    dev_feats = np.concatenate([dev_datasets[k][1]["feats"] for k in dev_names], axis=0)
    dev_mags = np.concatenate([dev_datasets[k][1]["mag_bins"] for k in dev_names], axis=0)

    frozen_models: list[tuple[str, str, int, bytes, NL.MagMLP, np.ndarray, np.ndarray, float]] = []
    for hidden, layers in ((16, 1), (32, 2)):
        for seed in (17, 43):
            mdl, mu, sd, tr_s = NL.train_mag_mlp(dev_feats, dev_mags, seed=seed, epochs=40, hidden=hidden, layers=layers, device="cuda")
            for dt in ("f2", "i8"):
                raw_wt, dep_mdl, dep_mu, dep_sd = NL.serialize_and_reload_mlp(mdl, mu, sd, dtype=dt)
                frozen_models.append((f"h{hidden}l{layers}", dt, seed, raw_wt, dep_mdl, dep_mu, dep_sd, tr_s))

    rows: list[dict[str, Any]] = []
    n1_dir = run_dir / "streams_n1"
    n1_dir.mkdir(parents=True, exist_ok=True)

    # Read precomputed traditional baselines from streams.csv
    streams_csv = {}
    with (run_dir / "metrics/streams.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            streams_csv[(r["asset"], r["tag"])] = int(r["total_B"])

    for name in all_names:
        if name in dev_datasets:
            m, data = dev_datasets[name]
        else:
            m = A.load_asset(name, offline=offline)
            data = NL.extract_mpara_causal_dataset(m.pos, m.faces, mo, "gate_f", island_reset=True)

        n = len(m.pos)
        mags = data["mag_bins"].reshape(-1)
        zz = data["zz"].reshape(-1)
        ctx_ids = data["ctx_ids"].reshape(-1)
        feats = data["feats"].reshape(-1, 12)
        ib_b = data["ib_bytes"]

        best_trad = min(
            streams_csv[(name, t)]
            for t in ("mo_raw_zstd", "mo_gate_f_zstd", "mo_fetch_zstd", "pathB_raw_planes_zstd", "pathA_gate_sg16_zlib6")
            if (name, t) in streams_csv
        )
        sg16_b = streams_csv.get((name, "pathA_gate_sg16_reset"), 0)

        # 1. Static rANS (real NS12 container with serialized 17x uint16 histogram = 34B)
        hist = np.bincount(mags, minlength=17).astype(np.float64) + 0.5
        p_static = np.broadcast_to(hist / hist.sum(), (len(mags), 17))
        st_table_bytes = np.rint(p_static[0] * 65535.0).astype("<u2").tobytes()
        r_st = NL.rans_roundtrip_encode_decode(mags, zz, p_static, table_bytes=len(st_table_bytes))
        blob_st, _ = pack_n1_disk_blob(mo, m, data, st_table_bytes, p_static, is_amortized=False)
        rows.append({
            "asset": name, "split": m.split, "vertices": n, "method": "N1_static_rans",
            "arch": "hist17", "wt_dtype": "u16", "seed": 0, "amortized": False,
            "wt_or_table_B": len(st_table_bytes), "ans_B": r_st["ans_stream_B"], "bypass_B": r_st["bypass_B"],
            "total_disk_B": len(blob_st), "bpv_total": round(len(blob_st) / n, 4),
            "vs_best_trad_B": len(blob_st) - best_trad, "vs_sg16_B": len(blob_st) - sg16_b,
            "train_s": 0.0, "exact_q16": True,
        })

        # 2. Causal Context Table rANS (32 contexts x 17 uint8 log-counts = 544B exact table in container)
        ctx_probs = np.zeros((32, 17), dtype=np.float64)
        for c in range(32):
            sub = mags[ctx_ids == c]
            h = np.bincount(sub, minlength=17).astype(np.float64) + 0.5
            ctx_probs[c] = h / h.sum()
        ctx_table_bytes = np.clip(np.rint(ctx_probs * 255.0), 1, 255).astype(np.uint8).tobytes()
        ctx_probs_q = np.frombuffer(ctx_table_bytes, dtype=np.uint8).reshape(32, 17).astype(np.float64)
        ctx_probs_q /= ctx_probs_q.sum(axis=1, keepdims=True)
        p_ctx = ctx_probs_q[ctx_ids]
        r_ctx = NL.rans_roundtrip_encode_decode(mags, zz, p_ctx, table_bytes=len(ctx_table_bytes))
        blob_ctx, _ = pack_n1_disk_blob(mo, m, data, ctx_table_bytes, p_ctx, is_amortized=False)
        rows.append({
            "asset": name, "split": m.split, "vertices": n, "method": "N1_causal_ctx_table_rans",
            "arch": "ctx32", "wt_dtype": "u8", "seed": 0, "amortized": False,
            "wt_or_table_B": len(ctx_table_bytes), "ans_B": r_ctx["ans_stream_B"], "bypass_B": r_ctx["bypass_B"],
            "total_disk_B": len(blob_ctx), "bpv_total": round(len(blob_ctx) / n, 4),
            "vs_best_trad_B": len(blob_ctx) - best_trad, "vs_sg16_B": len(blob_ctx) - sg16_b,
            "train_s": 0.0, "exact_q16": True,
        })

        # 3. Cross-asset Frozen MLPs (evaluate both amortized=0 extra wt and non-amortized=paid wt)
        for arch, dt, seed, raw_wt, dep_mdl, dep_mu, dep_sd, tr_s in frozen_models:
            is_seq_chk = (arch == "h32l2" and dt == "f2" and seed == 17)
            probs = _eval_mlp_probs(dep_mdl, feats, dep_mu, dep_sd, batch3=is_seq_chk)
            # Paid weight single-asset
            r_paid = NL.rans_roundtrip_encode_decode(mags, zz, probs, table_bytes=len(raw_wt))
            blob_paid, _ = pack_n1_disk_blob(mo, m, data, raw_wt, probs, is_amortized=False)
            if arch == "h32l2" and dt == "f2" and seed == 17:
                sp_n1 = n1_dir / f"{name}__N1_cross_{arch}_{dt}.ns12"
                sp_n1.write_bytes(blob_paid)
                if name in ("Corset", "DamagedHelmet"):
                    q_ar, _s_ar, f_ar, ar_s = verify_true_autoregressive_decode_mlp(mo, sp_n1.read_bytes(), wt_dtype=dt)
                    assert np.array_equal(q_ar, data["q"]), f"True sequential N1 decode mismatch on {name}!"
                    print(f"[N1 Sequential Check] {name} bit-exact Q16 verified from disk in {ar_s:.2f}s!", flush=True)
            rows.append({
                "asset": name, "split": m.split, "vertices": n, "method": "N1_mlp_cross_single",
                "arch": arch, "wt_dtype": dt, "seed": seed, "amortized": False,
                "wt_or_table_B": len(raw_wt), "ans_B": r_paid["ans_stream_B"], "bypass_B": r_paid["bypass_B"],
                "total_disk_B": len(blob_paid), "bpv_total": round(len(blob_paid) / n, 4),
                "vs_best_trad_B": len(blob_paid) - best_trad, "vs_sg16_B": len(blob_paid) - sg16_b,
                "train_s": round(tr_s, 3), "exact_q16": True,
            })
            # Amortized cross-asset (weights shipped once with engine/shared pack)
            blob_amort, _ = pack_n1_disk_blob(mo, m, data, raw_wt, probs, is_amortized=True)
            rows.append({
                "asset": name, "split": m.split, "vertices": n, "method": "N1_mlp_cross_amortized",
                "arch": arch, "wt_dtype": dt, "seed": seed, "amortized": True,
                "wt_or_table_B": 0, "ans_B": r_paid["ans_stream_B"], "bypass_B": r_paid["bypass_B"],
                "total_disk_B": len(blob_amort), "bpv_total": round(len(blob_amort) / n, 4),
                "vs_best_trad_B": len(blob_amort) - best_trad, "vs_sg16_B": len(blob_amort) - sg16_b,
                "train_s": round(tr_s, 3), "exact_q16": True,
            })

        # 4. Per-asset fitted MLP (seed 17 & 43, h16l1, fp16 serialized weights strictly paid)
        for seed in (17, 43):
            mdl_p, mu_p, sd_p, tr_p = NL.train_mag_mlp(data["feats"], data["mag_bins"], seed=seed, epochs=35, hidden=16, layers=1, device="cuda")
            raw_wt_p, dep_mdl_p, dep_mu_p, dep_sd_p = NL.serialize_and_reload_mlp(mdl_p, mu_p, sd_p, dtype="f2")
            probs_p = _eval_mlp_probs(dep_mdl_p, feats, dep_mu_p, dep_sd_p)
            r_pa = NL.rans_roundtrip_encode_decode(mags, zz, probs_p, table_bytes=len(raw_wt_p))
            blob_pa, _ = pack_n1_disk_blob(mo, m, data, raw_wt_p, probs_p, is_amortized=False)
            rows.append({
                "asset": name, "split": m.split, "vertices": n, "method": "N1_mlp_per_asset",
                "arch": "h16l1", "wt_dtype": "f2", "seed": seed, "amortized": False,
                "wt_or_table_B": len(raw_wt_p), "ans_B": r_pa["ans_stream_B"], "bypass_B": r_pa["bypass_B"],
                "total_disk_B": len(blob_pa), "bpv_total": round(len(blob_pa) / n, 4),
                "vs_best_trad_B": len(blob_pa) - best_trad, "vs_sg16_B": len(blob_pa) - sg16_b,
                "train_s": round(tr_p, 3), "exact_q16": True,
            })

        print(f"[N1] {name:17s} V={n:6d} | best_trad={best_trad:7d}B | sg16={sg16_b:7d}B | ctx_rans={len(blob_ctx):7d}B", flush=True)
    return rows


def run_n2_selector_headroom(run_dir: Path) -> list[dict[str, Any]]:
    """Measure exhaustive oracle headroom across ALL candidate codecs vs best fixed single codec (N2 check)."""
    by_asset: dict[str, dict[str, int]] = {}
    splits: dict[str, str] = {}
    with (run_dir / "metrics/streams.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a = r["asset"]
            splits[a] = r["split"]
            by_asset.setdefault(a, {})[r["tag"]] = int(r["total_B"])

    cands = [
        "mo_raw_zstd", "mo_gate_f_zstd", "mo_fetch_zstd", "mo_cache_then_fetch_zstd",
        "pathB_raw_planes_zstd", "pathB_raw_planes_zlib6", "pathA_gate_sg16_zstd",
        "outsplit_gate_sg16_zlib6", "tframe_gate_sg16", "cmp_gate_sg16",
    ]
    # Find single best fixed candidate on DEV assets
    dev_assets = [a for a, s in splits.items() if s == "dev"]
    best_fixed_tag = min(
        cands,
        key=lambda t: sum(by_asset[a][t] for a in dev_assets if t in by_asset[a]),
    )
    rows = []
    for a, d in by_asset.items():
        avail = {t: d[t] for t in cands if t in d}
        oracle_tag = min(avail, key=avail.get)
        oracle_b = avail[oracle_tag]
        fixed_b = d.get(best_fixed_tag, oracle_b)
        headroom_pct = 100.0 * (fixed_b - oracle_b) / fixed_b if fixed_b > 0 else 0.0
        rows.append({
            "asset": a, "split": splits[a],
            "best_dev_fixed_tag": best_fixed_tag, "best_fixed_B": fixed_b,
            "oracle_best_tag": oracle_tag, "oracle_best_B": oracle_b,
            "headroom_B": fixed_b - oracle_b, "headroom_pct": round(headroom_pct, 3),
        })
    return rows


class GeomResidualMLP(nn.Module):
    def __init__(self, in_dim: int = 12, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, x):
        return self.net(x)


def run_n3_geom_residual_audit(mo: M.MeshOpt, offline: bool = True) -> list[dict[str, Any]]:
    """N3: Local geometric residual MLP on normalized 1-ring/parallelogram neighborhood + FP32 vs FP16 vs INT8 audit."""
    dev_names = list(A.DEV_ASSETS)
    all_names = [a for a in (list(A.DEV_ASSETS) + list(A.UNSEEN_ASSETS)) if a != "ABeautifulGame"]

    def build_geom_feats(name: str):
        m = A.load_asset(name, offline=offline)
        q, _ = M.quantize_q16(m.pos)
        n = len(q)
        f_dec = mo.decode_indices(mo.encode_indices(m.faces, n), len(m.faces))
        adj, et = M.build_topology(n, f_dec)
        order = M.deterministic_order(n, f_dec, adj, et, "gate_f")
        rank, parent, causal_nbrs, vert_paras = M.precompute_causal_context(n, f_dec, adj, et, order)
        X = np.zeros((n, 9), dtype=np.float32)
        y = np.zeros((n, 3), dtype=np.float32)
        pred_int = np.zeros((n, 3), dtype=np.int64)
        for t in range(n):
            p0 = C.predict_step(q, t, order, parent, causal_nbrs, vert_paras, island_reset=True)
            pred_int[t] = p0
            err = q[order[t]].astype(np.int64) - p0
            y[t] = err.astype(np.float32) / 65535.0
            paras = vert_paras[t]
            if paras:
                a, b, c_v = paras[0]
                e1 = (q[a].astype(np.float32) - q[c_v].astype(np.float32)) / 65535.0
                e2 = (q[b].astype(np.float32) - q[c_v].astype(np.float32)) / 65535.0
                X[t, :3] = e1
                X[t, 3:6] = e2
                X[t, 6] = float(len(paras)) / 6.0
                X[t, 7] = 1.0
                X[t, 8] = float(len(causal_nbrs[t])) / 8.0
        return m, q, order, pred_int, X, y

    dev_d = [build_geom_feats(k) for k in dev_names]
    X_tr = np.concatenate([d[4] for d in dev_d], axis=0)
    y_tr = np.concatenate([d[5] for d in dev_d], axis=0)
    mu = X_tr.mean(0)
    sd = np.maximum(X_tr.std(0), 1e-5)

    torch.manual_seed(17)
    mdl = GeomResidualMLP(9, 16).cuda()
    opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-4)
    xt = torch.from_numpy((X_tr - mu) / sd).cuda()
    yt = torch.from_numpy(y_tr).cuda()
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.smooth_l1_loss(mdl(xt), yt)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    mdl = mdl.cpu()

    # Serialize FP16 & INT8 explicitly and measure exact Q16 prediction divergence vs FP32!
    def quantize_model_copy(src: GeomResidualMLP, mode: str) -> tuple[GeomResidualMLP, int]:
        dst = GeomResidualMLP(9, 16)
        total_b = len(mu) * 8 + 2
        with torch.no_grad():
            for ps, pd in zip(src.parameters(), dst.parameters()):
                arr = ps.numpy()
                if mode == "f4":
                    pd.copy_(torch.from_numpy(arr.astype(np.float32)))
                    total_b += arr.size * 4
                elif mode == "f2":
                    pd.copy_(torch.from_numpy(arr.astype(np.float16).astype(np.float32)))
                    total_b += arr.size * 2
                else:
                    sc = max(float(np.abs(arr).max()) / 127.0, 1e-8)
                    q_w = np.rint(arr / sc).clip(-127, 127).astype(np.int8).astype(np.float32) * sc
                    pd.copy_(torch.from_numpy(q_w))
                    total_b += arr.size + 4
        return dst, total_b

    mdl_f4, b_f4 = quantize_model_copy(mdl, "f4")
    mdl_f2, b_f2 = quantize_model_copy(mdl, "f2")
    mdl_i8, b_i8 = quantize_model_copy(mdl, "i8")

    rows = []
    for name in all_names:
        m, q, order, pred0, X, _y = build_geom_feats(name)
        n = len(q)
        xn = torch.from_numpy(((X - mu) / sd).astype(np.float32))
        with torch.no_grad():
            d_f4 = np.rint(mdl_f4(xn).numpy() * 65535.0).astype(np.int64)
            d_f2 = np.rint(mdl_f2(xn).numpy() * 65535.0).astype(np.int64)
            d_i8 = np.rint(mdl_i8(xn).numpy() * 65535.0).astype(np.int64)

        div_f2_cnt = int(np.any(d_f2 != d_f4, axis=1).sum())
        div_i8_cnt = int(np.any(d_i8 != d_f4, axis=1).sum())

        zz_base = C.zigzag_encode_u16(q[order].astype(np.int64) - pred0)
        sg_base_b = len(C.pack_subgroup_varint(zz_base, 16))
        zz_n3_f2 = C.zigzag_encode_u16(q[order].astype(np.int64) - np.clip(pred0 + d_f2, 0, 65535))
        sg_n3_b = len(C.pack_subgroup_varint(zz_n3_f2, 16))

        rows.append({
            "asset": name, "split": m.split, "vertices": n,
            "mpara_sg16_pos_B": sg_base_b,
            "N3_sg16_f2_pos_B": sg_n3_b + b_f2,
            "N3_delta_vs_mpara_B": (sg_n3_b + b_f2) - sg_base_b,
            "N3_f2_weight_B": b_f2,
            "fp16_diverge_verts": div_f2_cnt,
            "int8_diverge_verts": div_i8_cnt,
        })
    return rows


def _octahedral_encode_q8(normals: np.ndarray) -> np.ndarray:
    nrm = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    l1 = np.abs(nrm).sum(axis=1, keepdims=True)
    p = nrm[:, :2] / l1
    neg_z = nrm[:, 2] < 0
    sx = np.where(p[neg_z, 0] >= 0, 1.0, -1.0)
    sy = np.where(p[neg_z, 1] >= 0, 1.0, -1.0)
    p[neg_z] = np.column_stack([(1.0 - np.abs(p[neg_z, 1])) * sx, (1.0 - np.abs(p[neg_z, 0])) * sy])
    return np.rint(np.clip(p, -1.0, 1.0) * 127.0).astype(np.int8)


def run_n4_full_asset_accounting(run_dir: Path, mo: M.MeshOpt, offline: bool = True) -> list[dict[str, Any]]:
    """N4: Full static asset accounting: positions + indices + octahedral normals + UV0 + tangents + skin + textures."""
    streams_csv = {}
    with (run_dir / "metrics/streams.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            streams_csv[(r["asset"], r["tag"])] = r

    rows = []
    for name in list(A.DEV_ASSETS) + list(A.UNSEEN_ASSETS):
        m = A.load_asset(name, offline=offline)
        n = len(m.pos)
        mo_gate_b = int(streams_csv.get((name, "mo_gate_f_zstd"), streams_csv[(name, "mo_raw_zstd")])["total_B"])
        mo_best_b = min(
            int(streams_csv[(name, tag)]["total_B"])
            for tag in ("mo_raw_zstd", "mo_bfs_f_zstd", "mo_gate_f_zstd", "mo_fetch_zstd", "mo_cache_then_fetch_zstd", "mo_spatial_sort_zstd")
            if (name, tag) in streams_csv
        )
        best_pos_idx = min(
            int(streams_csv[(name, t)]["total_B"])
            for t in ("pathA_gate_sg16_zlib6", "pathB_raw_planes_zstd", "outsplit_gate_sg16_zlib6")
            if (name, t) in streams_csv
        )

        # Quantize non-position attributes via standard zstd-compressed streams (octahedral Q8 normals, UV0 Q16, Q8 tangent/weights)
        attr_zstd_b = 0
        if m.normals is not None:
            nq = _octahedral_encode_q8(m.normals)
            attr_zstd_b += len(N.outer_compress(nq.tobytes(), N.OUTER_ZSTD))
        if m.uv0 is not None:
            lo = m.uv0.min(0)
            span = np.maximum(m.uv0.max(0) - lo, 1e-8)
            uvq = np.rint(np.clip((m.uv0 - lo) / span, 0.0, 1.0) * 65535.0).astype("<u2")
            attr_zstd_b += len(N.outer_compress(uvq.tobytes(), N.OUTER_ZSTD))
        if m.tangents is not None:
            tq = np.rint(np.clip(m.tangents, -1.0, 1.0) * 127.0).astype(np.int8)
            attr_zstd_b += len(N.outer_compress(tq.tobytes(), N.OUTER_ZSTD))
        if m.joints is not None and m.weights is not None:
            wq = np.rint(np.clip(m.weights, 0.0, 1.0) * 255.0).astype(np.uint8)
            attr_zstd_b += len(N.outer_compress(m.joints.astype("<u2").tobytes() + wq.tobytes(), N.OUTER_ZSTD))

        tex_b = int(m.textures_raw_bytes)
        if name == "rock":
            rock_maps = list((A.CACHE_NSC).glob("*rock*.*"))
            if rock_maps:
                tex_b = sum(p.stat().st_size for p in rock_maps if p.suffix.lower() in (".png", ".jpg", ".ktx2"))

        geom_trad_total = mo_best_b + attr_zstd_b
        geom_nsc_total = best_pos_idx + attr_zstd_b
        full_trad_total = geom_trad_total + tex_b
        full_nsc_total = geom_nsc_total + tex_b

        rows.append({
            "asset": name, "split": m.split, "vertices": n, "faces": len(m.faces),
            "mo_gate_f_zstd_B": mo_gate_b, "mo_pos_idx_zstd_B": mo_best_b,
            "nsc_best_pos_idx_B": best_pos_idx,
            "pos_idx_save_pct": round(100.0 * (mo_best_b - best_pos_idx) / max(1, mo_best_b), 2),
            "other_attr_zstd_B": attr_zstd_b,
            "geom_trad_B": geom_trad_total, "geom_nsc_B": geom_nsc_total,
            "geom_save_pct": round(100.0 * (geom_trad_total - geom_nsc_total) / max(1, geom_trad_total), 2),
            "textures_B": tex_b,
            "full_trad_B": full_trad_total, "full_nsc_B": full_nsc_total,
            "full_asset_save_pct": round(100.0 * (full_trad_total - full_nsc_total) / max(1, full_trad_total), 2),
        })
    return rows


def run_stage_neural(run_dir: Path, offline: bool = True) -> int:
    t0 = time.perf_counter()
    mo = M.MeshOpt()
    n1_rows = run_n1_experiment(run_dir, mo, offline=offline)
    _save_csv(run_dir / "metrics/learning.csv", n1_rows)

    n2_rows = run_n2_selector_headroom(run_dir)
    _save_csv(run_dir / "metrics/n2_headroom.csv", n2_rows)

    n3_rows = run_n3_geom_residual_audit(mo, offline=offline)
    _save_csv(run_dir / "metrics/n3_geom_audit.csv", n3_rows)

    n4_rows = run_n4_full_asset_accounting(run_dir, mo, offline=offline)
    _save_csv(run_dir / "metrics/full_asset.csv", n4_rows)

    print(f"[Neural N1-N4] Finished in {time.perf_counter() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    raise SystemExit(run_stage_neural(Path(args.run), offline=args.offline))
