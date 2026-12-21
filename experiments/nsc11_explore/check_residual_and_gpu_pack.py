"""Test two focused NSC 11 questions:
1. GPU-friendly zero-zlib block coding: local_aabb_raw (on raw/gate_f/meshlet order) and
   subgroup-bitpacked mpara residuals (16-vertex subgroups, zero zlib).
2. Does a learned nonlinear corrector on top of Multi-Parallelogram (mpara) reduce real
   compressed bytes (accounting for model weights), using leave-one-asset-out training?
"""

import csv
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
import sys
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments/nsc"))

from blocks import quantize  # noqa: E402
from explore_predictors import (  # noqa: E402
    build_topology,
    deterministic_order,
    load_mesh,
    pack_byte_planes,
    pack_local_aabb,
    precompute_causal_context,
    predict_vertex,
    zigzag_decode_i64,
    zigzag_encode_u16,
)


def pack_subgroup_varint(zz: np.ndarray, subgroup: int = 16) -> bytes:
    """GPU-friendly zero-zlib bitpacking: each 16-vertex subgroup picks bit-width per axis."""
    n = len(zz)
    out = bytearray()
    for i in range(0, n, subgroup):
        sub = zz[i : i + subgroup]
        m = len(sub)
        bits = [int(sub[:, ax].max()).bit_length() for ax in range(3)]
        bit_hdr = bits[0] | (bits[1] << 5) | (bits[2] << 10)
        out.extend(struct.pack("<H", bit_hdr))
        chunks = []
        for ax, b in enumerate(bits):
            if b > 0:
                col = sub[:, ax].astype(np.uint32)[:, None]
                shifts = np.arange(b, dtype=np.uint32)[None, :]
                chunks.append(((col >> shifts) & 1).astype(np.uint8))
        if chunks:
            out.extend(np.packbits(np.hstack(chunks).ravel(), bitorder="little").tobytes())
    return bytes(out)


def unpack_subgroup_varint(payload: bytes, count: int, subgroup: int = 16) -> np.ndarray:
    out = np.empty((count, 3), dtype=np.uint16)
    off = 0
    for i in range(0, count, subgroup):
        m = min(subgroup, count - i)
        (bit_hdr,) = struct.unpack_from("<H", payload, off)
        off += 2
        bits = [(bit_hdr >> (5 * ax)) & 31 for ax in range(3)]
        total_bits = sum(bits) * m
        nbytes = (total_bits + 7) // 8
        if total_bits == 0:
            out[i : i + m] = 0
        else:
            raw_bits = np.unpackbits(
                np.frombuffer(payload[off : off + nbytes], dtype=np.uint8), bitorder="little"
            )[:total_bits].reshape(m, sum(bits))
            off += nbytes
            col_off = 0
            for ax, b in enumerate(bits):
                if b == 0:
                    out[i : i + m, ax] = 0
                else:
                    vals = raw_bits[:, col_off : col_off + b].astype(np.int32) @ (1 << np.arange(b, dtype=np.int32))
                    out[i : i + m, ax] = vals.astype(np.uint16)
                    col_off += b
    assert off == len(payload)
    return out


def extract_mpara_features(q: np.ndarray, order: np.ndarray, parent, causal_nbrs, vert_paras):
    """Extract causal geometric features + multi-parallelogram prediction for each vertex."""
    n = len(q)
    preds = np.zeros((n, 3), dtype=np.int64)
    feats = np.zeros((n, 10), dtype=np.float32)
    for t in range(n):
        p_mpara = predict_vertex(q, t, order, parent, causal_nbrs, vert_paras, "mpara")
        preds[t] = p_mpara
        nbrs = causal_nbrs[t]
        paras = vert_paras[t]
        if paras:
            all_p = np.stack(
                [np.clip(q[a].astype(np.int64) + q[b].astype(np.int64) - q[c].astype(np.int64), 0, 65535) for a, b, c in paras]
            )
            p0 = all_p[0]
            spread = (all_p.max(0) - all_p.min(0)) / 65535.0
            n_mean = q[nbrs].astype(np.float32).mean(0) if nbrs else p_mpara.astype(np.float32)
            diff_mean = (p_mpara - n_mean) / 65535.0
            diff_first = (p_mpara - p0) / 65535.0
            feats[t, 0:3] = diff_mean
            feats[t, 3:6] = spread
            feats[t, 6:9] = diff_first
            feats[t, 9] = min(len(paras), 6) / 6.0
    residuals = q[order].astype(np.int64) - preds
    # Wrap signed 16-bit residual
    mod = residuals & 0xFFFF
    signed = np.where(mod >= 32768, mod - 65536, mod)
    return preds, feats, signed


def main():
    cache = REPO / "data/nsc"
    out_dir = REPO / "runs/nsc11-explore-pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = {}
    for asset in ("rock", "BoomBox", "Corset"):
        pos, faces = load_mesh(asset, cache)
        q, scale = quantize(pos)
        n = len(q)
        adj, edge_tris = build_topology(n, faces)
        order = deterministic_order(n, faces, adj, edge_tris, "gate_f")
        _, parent, causal_nbrs, vert_paras = precompute_causal_context(n, faces, adj, edge_tris, order)
        preds, feats, signed = extract_mpara_features(q, order, parent, causal_nbrs, vert_paras)
        datasets[asset] = dict(q=q, scale=scale, faces=faces, order=order, preds=preds, feats=feats, signed=signed)

    # 1. GPU-friendly zero-zlib comparison (block=64, raw vs gate_f)
    gpu_rows = []
    for asset, d in datasets.items():
        q, n = d["q"], len(d["q"])
        for ord_name, order in (("raw", np.arange(n, dtype=np.int32)), ("gate_f", d["order"])):
            # local_aabb_raw B=64
            blk = 64
            hdr_b = 36 + ((n + blk - 1) // blk) * 3
            aabb_bytes = hdr_b + sum(len(pack_local_aabb(q[order[i : i + blk]], False, 6)) for i in range(0, n, blk))
            gpu_rows.append(dict(asset=asset, order=ord_name, method="local_aabb_raw_B64", bytes=aabb_bytes, bpv=round(aabb_bytes / n, 4)))
        # subgroup varint (zero-zlib) on mpara residuals in gate_f order
        zz = zigzag_encode_u16(d["signed"])
        sg_blob = pack_subgroup_varint(zz, 16)
        assert np.array_equal(unpack_subgroup_varint(sg_blob, n, 16), zz)
        sg_bytes = 36 + len(sg_blob)
        gpu_rows.append(dict(asset=asset, order="gate_f", method="mpara_subgroup16_varint", bytes=sg_bytes, bpv=round(sg_bytes / n, 4)))
        # + zlib6 for comparison
        sg_z_bytes = 36 + len(zlib.compress(sg_blob, 6))
        gpu_rows.append(dict(asset=asset, order="gate_f", method="mpara_subgroup16_varint_zlib6", bytes=sg_z_bytes, bpv=round(sg_z_bytes / n, 4)))
        # mpara + byte_planes + zlib6 (whole stream)
        bp_z_bytes = 36 + len(zlib.compress(pack_byte_planes(zz), 6))
        gpu_rows.append(dict(asset=asset, order="gate_f", method="mpara_byteplanes_zlib6_whole", bytes=bp_z_bytes, bpv=round(bp_z_bytes / n, 4)))

    print("=== Zero-Zlib GPU-Friendly vs Whole-Stream ===")
    for r in gpu_rows:
        print(f"{r['asset']:8s} {r['order']:7s} {r['method']:30s}: {r['bytes']:6d} B ({r['bpv']:.4f} B/v)")

    # 2. Leave-one-out neural residual corrector on top of mpara
    print("\n=== Leave-One-Out Neural Corrector on top of mpara (exact Q16 packed) ===")
    nn_rows = []
    for test_asset in ("rock", "BoomBox", "Corset"):
        train_x = np.vstack([datasets[a]["feats"] for a in datasets if a != test_asset])
        train_y = np.vstack([datasets[a]["signed"] for a in datasets if a != test_asset]).astype(np.float32) / 65535.0
        mu, sd = train_x.mean(0), np.maximum(train_x.std(0), 1e-5)

        torch.manual_seed(17)
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)
        )
        # Initialize output near zero so it starts at pure mpara
        torch.nn.init.zeros_(model[2].weight)
        torch.nn.init.zeros_(model[2].bias)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        tx = torch.from_numpy((train_x - mu) / sd)
        ty = torch.from_numpy(train_y)
        for _ in range(150):
            opt.zero_grad()
            # L1 loss aligns better with residual coding bit-length than L2
            loss = (model(tx) - ty).abs().mean()
            loss.backward()
            opt.step()

        # Evaluate on test asset (quantize weights to fp16 + include weight bytes!)
        td = datasets[test_asset]
        with torch.no_grad():
            corr_f = model(torch.from_numpy((td["feats"] - mu) / sd)).numpy() * 65535.0
        corr_i = np.rint(corr_f).astype(np.int64)
        # Only apply correction when para_cov > 0 (feats[:, 9] > 0)
        corr_i[td["feats"][:, 9] == 0] = 0

        wt_bytes = sum(p.numel() * 2 for p in model.parameters()) + (mu.size + sd.size) * 4  # fp16 weights + fp32 norm
        base_zz = zigzag_encode_u16(td["signed"])
        new_signed = td["signed"] - corr_i
        new_zz = zigzag_encode_u16(new_signed)

        # Verify bit-exact Q16 reconstruction
        rec_signed = zigzag_decode_i64(new_zz) + corr_i
        rec_q = ((td["preds"] + rec_signed) & 0xFFFF).astype(np.uint16)
        assert np.array_equal(rec_q, td["q"][td["order"]])

        base_bp_z = 36 + len(zlib.compress(pack_byte_planes(base_zz), 6))
        new_bp_z = 36 + wt_bytes + len(zlib.compress(pack_byte_planes(new_zz), 6))
        base_sg = 36 + len(pack_subgroup_varint(base_zz, 16))
        new_sg = 36 + wt_bytes + len(pack_subgroup_varint(new_zz, 16))

        mae_base = np.abs(td["signed"]).mean()
        mae_new = np.abs(new_signed).mean()
        nn_rows.append(dict(
            asset=test_asset,
            mae_mpara=round(float(mae_base), 3),
            mae_mpara_nn=round(float(mae_new), 3),
            wt_bytes=wt_bytes,
            mpara_bp_zlib6_B=base_bp_z,
            mpara_nn_bp_zlib6_B=new_bp_z,
            delta_zlib6_B=new_bp_z - base_bp_z,
            mpara_sg16_B=base_sg,
            mpara_nn_sg16_B=new_sg,
            delta_sg16_B=new_sg - base_sg,
        ))
        print(
            f"{test_asset:8s} | MAE: {mae_base:.2f} -> {mae_new:.2f} | "
            f"zlib6: {base_bp_z} -> {new_bp_z} ({new_bp_z - base_bp_z:+d} B, incl {wt_bytes}B wt) | "
            f"sg16: {base_sg} -> {new_sg} ({new_sg - base_sg:+d} B)"
        )

    with (out_dir / "gpu_pack_compare.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(gpu_rows[0]))
        w.writeheader()
        w.writerows(gpu_rows)
    with (out_dir / "nn_corrector.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(nn_rows[0]))
        w.writeheader()
        w.writerows(nn_rows)


if __name__ == "__main__":
    main()
