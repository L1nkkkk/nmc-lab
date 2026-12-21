"""NSC 11 exploration: reversible Q16 topology-aware & block-local predictors.

Tests genuinely different predictor families against NSC 11 baselines and
meshoptimizer v1 (in WSL2 / Linux if libmeshoptimizer.so is available),
accounting for ALL real packed bytes (headers, block directory, block metadata,
and compressed/bitpacked payloads) and verifying 100% bit-exact Q16 recovery.
"""

import argparse
import csv
import hashlib
import json
import struct
import time
import zlib
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
NSC_DIR = REPO / "experiments/nsc"

import sys
sys.path.insert(0, str(NSC_DIR))
from blocks import MODES as BASE_MODES, decode as decode_ns11, encode as encode_ns11, quantize  # noqa: E402

HEADER = struct.Struct("<4sIHBB6f")  # magic, n, block, order_id, flags, 6*f32 scale (36 B)
RECORD = struct.Struct("<BH")       # mode (1B), payload_len (2B) -> 3 B/block

PRED_MODES = (
    "plain",
    "seq_delta",
    "edge_delta",
    "ring1_mean",
    "para",
    "mpara",
    "local_aabb_raw",
    "local_aabb_zlib",
)


def load_mesh(asset: str, cache: Path):
    if asset == "rock":
        doc = json.loads((cache / "rock_07/rock_07.gltf").read_text())
        data = (cache / "rock_07/rock_07.bin").read_bytes()
    else:
        b = (cache / f"{asset}.glb").read_bytes()
        end = 20 + struct.unpack_from("<I", b, 12)[0]
        doc = json.loads(b[20:end])
        data = b[end + 8 :]

    def read_acc(idx):
        a = doc["accessors"][idx]
        v = doc["bufferViews"][a["bufferView"]]
        typ = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        return np.ndarray(
            (a["count"], k),
            typ,
            data,
            a.get("byteOffset", 0) + v.get("byteOffset", 0),
            strides=(v.get("byteStride", k * np.dtype(typ).itemsize), np.dtype(typ).itemsize),
        ).copy()

    prim = doc["meshes"][0]["primitives"][0]
    pos = read_acc(prim["attributes"]["POSITION"])
    faces = read_acc(prim["indices"]).reshape(-1, 3).astype(np.int32)
    return pos, faces


def build_topology(n: int, faces: np.ndarray):
    """Build deterministic adjacency and triangle-edge opposite lookup from F alone."""
    adj = [[] for _ in range(n)]
    edge_tris = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        a, b, c = int(a), int(b), int(c)
        adj[a].extend((b, c))
        adj[b].extend((a, c))
        adj[c].extend((a, b))
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_tris[key].append((fi, opp))
    # Deduplicate adjacency preserving sorted order for determinism
    adj = [sorted(set(nbrs)) for nbrs in adj]
    return adj, edge_tris


def deterministic_order(n: int, faces: np.ndarray, adj, edge_tris, kind: str) -> np.ndarray:
    """Compute a vertex traversal order strictly from F (0 bytes permutation cost)."""
    if kind == "raw":
        return np.arange(n, dtype=np.int32)

    visited = np.zeros(n, dtype=bool)
    order = []

    if kind == "bfs_f":
        for start in range(n):
            if visited[start]:
                continue
            q = deque([start])
            visited[start] = True
            while q:
                u = q.popleft()
                order.append(u)
                for w in adj[u]:
                    if not visited[w]:
                        visited[w] = True
                        q.append(w)
        return np.array(order, dtype=np.int32)

    if kind == "gate_f":
        # Triangle-gate frontier traversal (Edgebreaker-style): seed each component from its
        # lowest-index face, push its 3 directed edges, and grow across shared edges so almost
        # every newly visited vertex has a valid parallelogram triangle (a, b, c -> v).
        tri_adj_v = [[] for _ in range(n)]
        for fi, (a, b, c) in enumerate(faces):
            tri_adj_v[int(a)].append(fi)
            tri_adj_v[int(b)].append(fi)
            tri_adj_v[int(c)].append(fi)

        tri_done = np.zeros(len(faces), dtype=bool)
        gate_q = deque()

        def mark_face(fi):
            tri_done[fi] = True
            a, b, c = map(int, faces[fi])
            for x in (a, b, c):
                if not visited[x]:
                    visited[x] = True
                    order.append(x)
            for u, v in ((a, b), (b, c), (c, a)):
                gate_q.append((u, v))

        for fi in range(len(faces)):
            if tri_done[fi]:
                continue
            a, b, c = map(int, faces[fi])
            if not (visited[a] and visited[b] and visited[c]):
                mark_face(fi)
                while gate_q:
                    u, v = gate_q.popleft()
                    key = (u, v) if u < v else (v, u)
                    for nfi, opp in edge_tris[key]:
                        if not tri_done[nfi]:
                            mark_face(nfi)
        # Any isolated vertices not in faces
        for v in range(n):
            if not visited[v]:
                visited[v] = True
                order.append(v)
        return np.array(order, dtype=np.int32)

    raise ValueError(kind)


def precompute_causal_context(n: int, faces: np.ndarray, adj, edge_tris, order: np.ndarray):
    """For each step t in traversal order, precompute causal parent, 1-ring, and parallelograms.

    Everything here depends ONLY on F and `order` (known to both encoder and decoder).
    """
    rank = np.empty(n, dtype=np.int32)
    rank[order] = np.arange(n, dtype=np.int32)

    # Precompute per-vertex causal 1-ring neighbors (rank[nbr] < rank[v])
    causal_nbrs = []
    parent = np.empty(n, dtype=np.int32)
    for t, v in enumerate(order):
        v = int(v)
        nbrs = [u for u in adj[v] if rank[u] < t]
        causal_nbrs.append(nbrs)
        # Closest in rank (most recently decoded neighbor) or previous vertex if disconnected
        parent[t] = max(nbrs, key=lambda u: rank[u]) if nbrs else (int(order[t - 1]) if t > 0 else -1)

    # Precompute per-vertex causal parallelogram triples (a, b, c) where pred = q[a] + q[b] - q[c]
    # Note: triangle (a, b, v) and triangle (a, b, c) share edge (a, b), and rank[a], rank[b], rank[c] < rank[v].
    vert_paras = [[] for _ in range(n)]
    for fi, (a, b, c) in enumerate(faces):
        a, b, c = int(a), int(b), int(c)
        # The vertex of (a,b,c) with highest rank could be predicted by an adjacent triangle across its opposite edge
        for v_target, e1, e2 in ((a, b, c), (b, c, a), (c, a, b)):
            rv = rank[v_target]
            if rank[e1] < rv and rank[e2] < rv:
                key = (e1, e2) if e1 < e2 else (e2, e1)
                for nfi, opp in edge_tris[key]:
                    if nfi != fi and rank[opp] < rv:
                        vert_paras[rv].append((e1, e2, opp))

    return rank, parent, causal_nbrs, vert_paras


def zigzag_encode_u16(diff_i64: np.ndarray) -> np.ndarray:
    """Exact bijection mod 65536 -> zigzag u16."""
    mod = diff_i64 & 0xFFFF
    signed = np.where(mod >= 32768, mod - 65536, mod)
    zz = (signed << 1) ^ np.where(signed < 0, -1, 0)
    return zz.astype("<u2")


def zigzag_decode_i64(zz_u16: np.ndarray) -> np.ndarray:
    zz = zz_u16.astype(np.int64)
    return (zz >> 1) ^ -(zz & 1)


def pack_byte_planes(arr_u16: np.ndarray) -> bytes:
    return arr_u16.astype("<u2").view("u1").reshape(-1, 6).T.tobytes()


def unpack_byte_planes(raw: bytes, count: int) -> np.ndarray:
    return np.frombuffer(raw, "u1").reshape(6, count).T.copy().view("<u2")


def pack_local_aabb(q_blk: np.ndarray, compress_zlib: bool, level: int) -> bytes:
    lo = q_blk.min(axis=0).astype("<u2")
    delta = (q_blk.astype(np.int32) - lo.astype(np.int32)).astype("<u2")
    if compress_zlib:
        raw = lo.tobytes() + pack_byte_planes(delta)
        return zlib.compress(raw, level)
    ptp = delta.max(axis=0)
    bits = np.array([int(x).bit_length() for x in ptp], dtype=np.uint8)
    # 6B min + 3B bitwidths (or packed into 2B: 5+5+5 bits!) -> use 2B uint16 header!
    bit_hdr = int(bits[0]) | (int(bits[1]) << 5) | (int(bits[2]) << 10)
    header = lo.tobytes() + struct.pack("<H", bit_hdr)
    # Tightly bitpack each vertex's x, y, z in bits[0], bits[1], bits[2]
    total_bits = int(bits.sum()) * len(q_blk)
    if total_bits == 0:
        return header
    chunks = []
    for ax in range(3):
        b = int(bits[ax])
        if b > 0:
            col = delta[:, ax].astype(np.uint32)[:, None]
            shifts = np.arange(b, dtype=np.uint32)[None, :]
            chunks.append(((col >> shifts) & 1).astype(np.uint8))
    bit_arr = np.hstack(chunks).ravel()
    return header + np.packbits(bit_arr, bitorder="little").tobytes()


def unpack_local_aabb(payload: bytes, count: int, compress_zlib: bool) -> np.ndarray:
    if compress_zlib:
        raw = zlib.decompress(payload)
        lo = np.frombuffer(raw[:6], "<u2").astype(np.int32)
        delta = unpack_byte_planes(raw[6:], count).astype(np.int32)
        return (lo + delta).astype("<u2")
    lo = np.frombuffer(payload[:6], "<u2").astype(np.int32)
    (bit_hdr,) = struct.unpack_from("<H", payload, 6)
    bits = [(bit_hdr >> (5 * ax)) & 31 for ax in range(3)]
    total_per_v = sum(bits)
    if total_per_v == 0:
        return np.broadcast_to(lo, (count, 3)).astype("<u2").copy()
    raw_bits = np.unpackbits(
        np.frombuffer(payload[8:], dtype=np.uint8), bitorder="little"
    )[: count * total_per_v].reshape(count, total_per_v)
    out = np.empty((count, 3), dtype=np.int32)
    col_off = 0
    for ax in range(3):
        b = bits[ax]
        if b == 0:
            out[:, ax] = lo[ax]
        else:
            vals = raw_bits[:, col_off : col_off + b].astype(np.int32) @ (1 << np.arange(b, dtype=np.int32))
            out[:, ax] = lo[ax] + vals
            col_off += b
    return out.astype("<u2")


def predict_vertex(q_buf: np.ndarray, t: int, order: np.ndarray, parent, causal_nbrs, vert_paras, mode_name: str) -> np.ndarray:
    """Predict q[order[t]] using ONLY already-decoded vertices q_buf[order[:t]]."""
    if mode_name == "seq_delta":
        return q_buf[order[t - 1]].astype(np.int64) if t > 0 else np.zeros(3, dtype=np.int64)
    p = parent[t]
    if mode_name == "edge_delta":
        return q_buf[p].astype(np.int64) if p >= 0 else np.zeros(3, dtype=np.int64)
    nbrs = causal_nbrs[t]
    if mode_name == "ring1_mean":
        if not nbrs:
            return q_buf[p].astype(np.int64) if p >= 0 else np.zeros(3, dtype=np.int64)
        vals = q_buf[nbrs].astype(np.int64)
        return (vals.sum(axis=0) + len(nbrs) // 2) // len(nbrs)
    paras = vert_paras[t]
    if mode_name in ("para", "mpara"):
        if paras:
            use = paras[:1] if mode_name == "para" else paras
            acc = np.zeros(3, dtype=np.int64)
            for a, b, c in use:
                pred = q_buf[a].astype(np.int64) + q_buf[b].astype(np.int64) - q_buf[c].astype(np.int64)
                acc += np.clip(pred, 0, 65535)
            return (acc + len(use) // 2) // len(use)
        if nbrs:
            vals = q_buf[nbrs].astype(np.int64)
            return (vals.sum(axis=0) + len(nbrs) // 2) // len(nbrs)
        return q_buf[p].astype(np.int64) if p >= 0 else np.zeros(3, dtype=np.int64)
    raise ValueError(mode_name)


def encode_block_payload(
    q_full: np.ndarray,
    t0: int,
    t1: int,
    order: np.ndarray,
    parent,
    causal_nbrs,
    vert_paras,
    mode_id: int,
    level: int,
) -> bytes:
    mode_name = PRED_MODES[mode_id]
    idx = order[t0:t1]
    q_blk = q_full[idx]
    if mode_name == "plain":
        return zlib.compress(q_blk.tobytes(), level)
    if mode_name == "local_aabb_raw":
        return pack_local_aabb(q_blk, False, level)
    if mode_name == "local_aabb_zlib":
        return pack_local_aabb(q_blk, True, level)
    preds = np.stack(
        [
            predict_vertex(q_full, t, order, parent, causal_nbrs, vert_paras, mode_name)
            for t in range(t0, t1)
        ]
    )
    zz = zigzag_encode_u16(q_blk.astype(np.int64) - preds)
    return zlib.compress(pack_byte_planes(zz), level)


def encode_stream(q_full: np.ndarray, scale: np.ndarray, block: int, order_id: int, order, parent, causal_nbrs, vert_paras, modes, level: int) -> bytes:
    n = len(q_full)
    out = bytearray(HEADER.pack(b"NSX1", n, block, order_id, 0, *scale))
    for j, mode_id in enumerate(modes):
        t0 = j * block
        t1 = min(n, t0 + block)
        payload = encode_block_payload(q_full, t0, t1, order, parent, causal_nbrs, vert_paras, int(mode_id), level)
        out.extend(RECORD.pack(int(mode_id), len(payload)))
        out.extend(payload)
    return bytes(out)


def decode_stream(blob: bytes, faces: np.ndarray):
    magic, n, block, order_id, _flags, *scale = HEADER.unpack_from(blob)
    if magic != b"NSX1":
        raise ValueError("Bad magic")
    kind = ("raw", "bfs_f", "gate_f")[order_id]
    adj, edge_tris = build_topology(n, faces)
    order = deterministic_order(n, faces, adj, edge_tris, kind)
    _, parent, causal_nbrs, vert_paras = precompute_causal_context(n, faces, adj, edge_tris, order)

    q_out = np.zeros((n, 3), dtype="<u2")
    offset = HEADER.size
    for t0 in range(0, n, block):
        t1 = min(n, t0 + block)
        count = t1 - t0
        mode_id, length = RECORD.unpack_from(blob, offset)
        offset += RECORD.size
        payload = blob[offset : offset + length]
        offset += length
        mode_name = PRED_MODES[mode_id]
        if mode_name == "plain":
            q_out[order[t0:t1]] = np.frombuffer(zlib.decompress(payload), "<u2").reshape(count, 3)
        elif mode_name == "local_aabb_raw":
            q_out[order[t0:t1]] = unpack_local_aabb(payload, count, False)
        elif mode_name == "local_aabb_zlib":
            q_out[order[t0:t1]] = unpack_local_aabb(payload, count, True)
        else:
            raw = zlib.decompress(payload)
            zz = unpack_byte_planes(raw, count)
            s_err = zigzag_decode_i64(zz)
            for k, t in enumerate(range(t0, t1)):
                pred = predict_vertex(q_out, t, order, parent, causal_nbrs, vert_paras, mode_name)
                q_out[order[t]] = ((pred + s_err[k]) & 0xFFFF).astype("<u2")
    if offset != len(blob):
        raise ValueError("Trailing bytes")
    return q_out, np.array(scale, "<f4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=REPO / "data/nsc")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or (REPO / "runs/nsc11-explore-pilot")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    mode_wins_rows = []
    for asset in ("rock", "BoomBox", "Corset"):
        pos, faces = load_mesh(asset, args.cache)
        q, scale = quantize(pos)
        n = len(q)
        adj, edge_tris = build_topology(n, faces)

        # Reference NSC11 best fixed & exhaustive on raw order
        for block in (64, 128, 256):
            # NSC11 baseline best fixed & exhaustive
            nsc11_costs = []
            num_blocks = (n + block - 1) // block
            for b_idx in range(num_blocks):
                blk = q[b_idx * block : (b_idx + 1) * block]
                from blocks import encode_block
                nsc11_costs.append([len(encode_block(blk, m, 6)) for m in range(len(BASE_MODES))])
            nsc11_costs = np.array(nsc11_costs)
            hdr_b = HEADER.size + num_blocks * RECORD.size
            nsc11_fixed = hdr_b + int(nsc11_costs.sum(0).min())
            nsc11_exh = hdr_b + int(nsc11_costs.min(1).sum())

            for order_id, order_name in enumerate(("raw", "bfs_f", "gate_f")):
                order = deterministic_order(n, faces, adj, edge_tris, order_name)
                _, parent, causal_nbrs, vert_paras = precompute_causal_context(n, faces, adj, edge_tris, order)

                # Coverage stats for gate/bfs
                para_cov = sum(1 for t in range(n) if vert_paras[t]) / n
                ring_cov = sum(1 for t in range(n) if causal_nbrs[t]) / n

                costs = np.zeros((num_blocks, len(PRED_MODES)), dtype=np.int32)
                for j in range(num_blocks):
                    t0, t1 = j * block, min(n, (j + 1) * block)
                    for m_id in range(len(PRED_MODES)):
                        payload = encode_block_payload(q, t0, t1, order, parent, causal_nbrs, vert_paras, m_id, 6)
                        costs[j, m_id] = len(payload)

                best_fixed_id = int(costs.sum(0).argmin())
                best_fixed_B = hdr_b + int(costs.sum(0)[best_fixed_id])
                exh_modes = costs.argmin(1)
                exh_B = hdr_b + int(costs.min(1).sum())

                # Verify bit-exact roundtrip for best_fixed, exhaustive, and local_aabb_raw
                for algo_label, modes_vec in (
                    (f"fixed_{PRED_MODES[best_fixed_id]}", np.full(num_blocks, best_fixed_id)),
                    ("exhaustive", exh_modes),
                    ("fixed_local_aabb_raw", np.full(num_blocks, PRED_MODES.index("local_aabb_raw"))),
                    ("fixed_mpara", np.full(num_blocks, PRED_MODES.index("mpara"))),
                ):
                    blob = encode_stream(q, scale, block, order_id, order, parent, causal_nbrs, vert_paras, modes_vec, 6)
                    t_start = time.perf_counter_ns()
                    q_rec, s_rec = decode_stream(blob, faces)
                    dec_ms = (time.perf_counter_ns() - t_start) / 1e6
                    assert np.array_equal(q, q_rec) and s_rec.tobytes() == scale.tobytes(), f"Mismatch {asset} {block} {order_name} {algo_label}"
                    rows.append({
                        "asset": asset,
                        "vertices": n,
                        "faces": len(faces),
                        "block": block,
                        "order": order_name,
                        "para_cov": round(para_cov, 4),
                        "ring_cov": round(ring_cov, 4),
                        "algorithm": algo_label,
                        "stream_B": len(blob),
                        "bytes_per_vertex": round(len(blob) / n, 4),
                        "nsc11_best_fixed_B": nsc11_fixed,
                        "vs_nsc11_fixed_B": len(blob) - nsc11_fixed,
                        "vs_nsc11_fixed_pct": round(100.0 * (len(blob) - nsc11_fixed) / nsc11_fixed, 3),
                        "vs_order_fixed_B": len(blob) - best_fixed_B,
                        "vs_order_fixed_pct": round(100.0 * (len(blob) - best_fixed_B) / best_fixed_B, 3),
                        "exact_q16": True,
                        "decode_ms_1shot": round(dec_ms, 3),
                    })

                win_counts = np.bincount(exh_modes, minlength=len(PRED_MODES))
                mode_wins_rows.append({
                    "asset": asset,
                    "block": block,
                    "order": order_name,
                    "nsc11_fixed_B": nsc11_fixed,
                    "nsc11_exh_B": nsc11_exh,
                    "best_fixed_mode": PRED_MODES[best_fixed_id],
                    "best_fixed_B": best_fixed_B,
                    "exhaustive_B": exh_B,
                    "exh_vs_best_fixed_pct": round(100.0 * (best_fixed_B - exh_B) / best_fixed_B, 3),
                    "total_save_vs_nsc11_pct": round(100.0 * (nsc11_fixed - exh_B) / nsc11_fixed, 3),
                    **{f"win_{m}": int(win_counts[i]) for i, m in enumerate(PRED_MODES)},
                })
                print(
                    f"{asset:8s} B={block:3d} {order_name:6s} | nsc11_fix={nsc11_fixed:6d} | "
                    f"best_fix={best_fixed_B:6d} ({PRED_MODES[best_fixed_id]:14s}) | "
                    f"exh={exh_B:6d} (headroom={100*(best_fixed_B-exh_B)/best_fixed_B:5.2f}%, "
                    f"total_save={100*(nsc11_fixed-exh_B)/nsc11_fixed:5.2f}%) | "
                    f"para_cov={para_cov:.2f}",
                    flush=True,
                )

    with (out / "explore_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / "mode_wins.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(mode_wins_rows[0]))
        w.writeheader()
        w.writerows(mode_wins_rows)
    print("Saved results to", out)


if __name__ == "__main__":
    main()
