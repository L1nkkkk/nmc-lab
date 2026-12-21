"""Reversible Q16 geometry predictors, packers, bounded-depth paged codecs, and full NS12 encode/decode."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from container import (
    CONTRACT_RENDER_EQUIV,
    CONTRACT_STRICT_CORNER,
    OUTER_NONE,
    OUTER_ZLIB6,
    PAGE_ENTRY,
    SEC_INDEX,
    SEC_PAGE_TABLE,
    SEC_POS,
    decode_index_section,
    encode_index_section,
    outer_compress,
    outer_decompress,
    pack_ns12,
    parse_ns12,
)
from mesh_ops import (
    MeshOpt,
    build_topology,
    canonical_faces,
    deterministic_order,
    precompute_causal_context,
    quantize_q16,
)

CODEC_RAW_Q16 = 0
CODEC_MESHOPT_V1 = 1
CODEC_LOCAL_AABB_RAW = 2
CODEC_MPARA_SG = 3
CODEC_MPARA_CMP_SG = 4
CODEC_MPARA_PLANES = 5
CODEC_BOUNDED_MPARA_PAGES = 6
CODEC_RANS_N1 = 7
CODEC_LOCAL_GEOM_N3 = 8
CODEC_TANGENT_FRAME_SG = 9
CODEC_OUTLIER_SPLIT_SG = 10

CODEC_NAMES = {
    0: "raw_q16",
    1: "meshopt_v1",
    2: "local_aabb_raw",
    3: "mpara_sg",
    4: "mpara_cmp_sg",
    5: "mpara_planes",
    6: "bounded_mpara_pages",
    7: "rans_n1",
    8: "local_geom_n3",
    9: "tangent_frame_sg",
    10: "outlier_split_sg",
}

ORDER_NAMES = ("raw", "bfs_f", "gate_f", "fetch", "cache_then_fetch", "spatial_sort")


def zigzag_encode_u16(diff_i64: np.ndarray) -> np.ndarray:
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


def pack_subgroup_varint(zz: np.ndarray, subgroup: int = 16) -> bytes:
    n = len(zz)
    out = bytearray()
    for i in range(0, n, subgroup):
        sub = zz[i : i + subgroup]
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
        if off + 2 > len(payload):
            raise ValueError("Truncated subgroup header")
        (bit_hdr,) = struct.unpack_from("<H", payload, off)
        off += 2
        bits = [(bit_hdr >> (5 * ax)) & 31 for ax in range(3)]
        total_bits = sum(bits) * m
        nbytes = (total_bits + 7) // 8
        if off + nbytes > len(payload):
            raise ValueError("Truncated subgroup bits")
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
    if off != len(payload):
        raise ValueError(f"Subgroup varint length mismatch: {off} != {len(payload)}")
    return out


def pack_outlier_split_sg(zz: np.ndarray, subgroup: int = 16) -> bytes:
    """New Mechanism Y: if 1-3 outliers inflate a subgroup, encode low bits + 16-bit mask + outlier extras."""
    n = len(zz)
    out = bytearray()
    for i in range(0, n, subgroup):
        sub = zz[i : i + subgroup]
        m = len(sub)
        max_b = [int(sub[:, ax].max()).bit_length() for ax in range(3)]
        plain_bits = 2 + (sum(max_b) * m + 7) // 8

        # Try splitting each axis independently at best threshold b_base < max_b[ax]
        best_axes = []
        split_bits = 2
        for ax in range(3):
            mb = max_b[ax]
            best_b = mb
            best_cost = 2 + (mb * m + 7) // 8
            if mb >= 4 and m >= 4:
                col_b = np.array([int(x).bit_length() for x in sub[:, ax]])
                for b_try in range(0, mb - 1):
                    out_mask = col_b > b_try
                    k_out = int(out_mask.sum())
                    if k_out == 0 or k_out > 4:
                        continue
                    # 2B mask + b_try*m low bits + (mb - b_try)*k_out extra high bits
                    c_bytes = 2 + (b_try * m + (mb - b_try) * k_out + 7) // 8
                    if c_bytes < best_cost:
                        best_cost = c_bytes
                        best_b = b_try
            best_axes.append((best_b, mb))
            split_bits += best_cost if best_b < mb else (mb * m + 7) // 8

        # Pack with 2-byte header: 5b*3 base_bits + 1b has_split_flags_byte
        use_split = any(b < mb for b, mb in best_axes) and (split_bits < plain_bits)
        if not use_split:
            hdr = max_b[0] | (max_b[1] << 5) | (max_b[2] << 10)
            out.extend(struct.pack("<H", hdr))
            chunks = []
            for ax, b in enumerate(max_b):
                if b > 0:
                    chunks.append(((sub[:, ax].astype(np.uint32)[:, None] >> np.arange(b, dtype=np.uint32)[None, :]) & 1).astype(np.uint8))
            if chunks:
                out.extend(np.packbits(np.hstack(chunks).ravel(), bitorder="little").tobytes())
        else:
            b0, b1, b2 = [x[0] for x in best_axes]
            hdr = b0 | (b1 << 5) | (b2 << 10) | (1 << 15)
            out.extend(struct.pack("<H", hdr))
            split_mask = sum((1 << ax) for ax, (b, mb) in enumerate(best_axes) if b < mb)
            out.append(split_mask)
            for ax, (b_base, mb) in enumerate(best_axes):
                if b_base < mb:
                    col = sub[:, ax].astype(np.uint32)
                    out_idx = np.flatnonzero(col >= (1 << b_base))
                    mask16 = sum((1 << int(j)) for j in out_idx)
                    out.extend(struct.pack("<HB", mask16, mb))
                    bit_list = []
                    if b_base > 0:
                        low_b = ((col[:, None] >> np.arange(b_base, dtype=np.uint32)[None, :]) & 1).astype(np.uint8).ravel()
                        bit_list.append(low_b)
                    hi_b = (((col[out_idx] >> b_base)[:, None] >> np.arange(mb - b_base, dtype=np.uint32)[None, :]) & 1).astype(np.uint8).ravel()
                    bit_list.append(hi_b)
                    out.extend(np.packbits(np.concatenate(bit_list), bitorder="little").tobytes())
                elif b_base > 0:
                    raw_b = ((sub[:, ax].astype(np.uint32)[:, None] >> np.arange(b_base, dtype=np.uint32)[None, :]) & 1).astype(np.uint8).ravel()
                    out.extend(np.packbits(raw_b, bitorder="little").tobytes())
    return bytes(out)


def unpack_outlier_split_sg(payload: bytes, count: int, subgroup: int = 16) -> np.ndarray:
    out = np.empty((count, 3), dtype=np.uint16)
    off = 0
    for i in range(0, count, subgroup):
        m = min(subgroup, count - i)
        (hdr,) = struct.unpack_from("<H", payload, off)
        off += 2
        b_list = [(hdr >> (5 * ax)) & 31 for ax in range(3)]
        is_split = bool((hdr >> 15) & 1)
        if not is_split:
            tot = sum(b_list) * m
            nb = (tot + 7) // 8
            if tot == 0:
                out[i : i + m] = 0
            else:
                rb = np.unpackbits(np.frombuffer(payload[off : off + nb], dtype=np.uint8), bitorder="little")[:tot].reshape(m, sum(b_list))
                off += nb
                co = 0
                for ax, b in enumerate(b_list):
                    if b == 0:
                        out[i : i + m, ax] = 0
                    else:
                        out[i : i + m, ax] = (rb[:, co : co + b].astype(np.int32) @ (1 << np.arange(b))).astype(np.uint16)
                        co += b
        else:
            split_mask = payload[off]
            off += 1
            for ax in range(3):
                b_base = b_list[ax]
                if (split_mask >> ax) & 1:
                    mask16, mb = struct.unpack_from("<HB", payload, off)
                    off += 3
                    out_idx = [j for j in range(m) if (mask16 >> j) & 1]
                    tot_bits = b_base * m + (mb - b_base) * len(out_idx)
                    nb = (tot_bits + 7) // 8
                    rb = np.unpackbits(np.frombuffer(payload[off : off + nb], dtype=np.uint8), bitorder="little")[:tot_bits]
                    off += nb
                    vals = np.zeros(m, dtype=np.uint32)
                    pos_b = 0
                    if b_base > 0:
                        low = rb[: b_base * m].reshape(m, b_base).astype(np.uint32) @ (1 << np.arange(b_base, dtype=np.uint32))
                        vals += low
                        pos_b = b_base * m
                    hi_w = mb - b_base
                    if len(out_idx) > 0:
                        hi = rb[pos_b:].reshape(len(out_idx), hi_w).astype(np.uint32) @ (1 << np.arange(hi_w, dtype=np.uint32))
                        vals[out_idx] |= (hi << b_base)
                    out[i : i + m, ax] = vals.astype(np.uint16)
                else:
                    tot_bits = b_base * m
                    if tot_bits == 0:
                        out[i : i + m, ax] = 0
                    else:
                        nb = (tot_bits + 7) // 8
                        rb = np.unpackbits(np.frombuffer(payload[off : off + nb], dtype=np.uint8), bitorder="little")[:tot_bits].reshape(m, b_base)
                        off += nb
                        out[i : i + m, ax] = (rb.astype(np.int32) @ (1 << np.arange(b_base))).astype(np.uint16)
    assert off == len(payload)
    return out


def pack_local_aabb_blocks(q_ordered: np.ndarray, block: int = 64) -> bytes:
    """GPU-parallel block-local AABB packing (zero cross-vertex dependency)."""
    n = len(q_ordered)
    out = bytearray()
    for i in range(0, n, block):
        blk = q_ordered[i : i + block]
        lo = blk.min(axis=0).astype("<u2")
        delta = (blk.astype(np.int32) - lo.astype(np.int32)).astype("<u2")
        bits = [int(delta[:, ax].max()).bit_length() for ax in range(3)]
        hdr = bits[0] | (bits[1] << 5) | (bits[2] << 10)
        out.extend(lo.tobytes())
        out.extend(struct.pack("<H", hdr))
        chunks = []
        for ax, b in enumerate(bits):
            if b > 0:
                chunks.append(((delta[:, ax].astype(np.uint32)[:, None] >> np.arange(b, dtype=np.uint32)[None, :]) & 1).astype(np.uint8))
        if chunks:
            out.extend(np.packbits(np.hstack(chunks).ravel(), bitorder="little").tobytes())
    return bytes(out)


def unpack_local_aabb_blocks(payload: bytes, count: int, block: int = 64) -> np.ndarray:
    out = np.empty((count, 3), dtype="<u2")
    off = 0
    for i in range(0, count, block):
        m = min(block, count - i)
        if off + 8 > len(payload):
            raise ValueError("Truncated local_aabb header")
        lo = np.frombuffer(payload, "<u2", 3, off).astype(np.int32)
        (hdr,) = struct.unpack_from("<H", payload, off + 6)
        off += 8
        bits = [(hdr >> (5 * ax)) & 31 for ax in range(3)]
        tot = sum(bits) * m
        nb = (tot + 7) // 8
        if off + nb > len(payload):
            raise ValueError("Truncated local_aabb body")
        if tot == 0:
            out[i : i + m] = lo.astype("<u2")
        else:
            rb = np.unpackbits(np.frombuffer(payload[off : off + nb], dtype=np.uint8), bitorder="little")[:tot].reshape(m, sum(bits))
            off += nb
            co = 0
            for ax, b in enumerate(bits):
                if b == 0:
                    out[i : i + m, ax] = lo[ax]
                else:
                    vals = rb[:, co : co + b].astype(np.int32) @ (1 << np.arange(b, dtype=np.int32))
                    out[i : i + m, ax] = (lo[ax] + vals).astype("<u2")
                    co += b
    if off != len(payload):
        raise ValueError("Trailing bytes in local_aabb")
    return out


def predict_step(
    q_buf: np.ndarray,
    t: int,
    order: np.ndarray,
    parent: np.ndarray,
    causal_nbrs: list[list[int]],
    vert_paras: list[list[tuple[int, int, int]]],
    island_reset: bool = False,
    cmp_cos_thresh: float | None = None,
) -> np.ndarray:
    """Deterministic causal integer predictor using ONLY already-decoded vertices q_buf[order[:t]]."""
    tri = vert_paras[t]
    if tri:
        if cmp_cos_thresh is not None and len(tri) > 1:
            # Constrained Multi-Parallelogram: drop parallelogram predictions inconsistent with 1st/median
            cands = np.array(
                [
                    [min(65535, max(0, int(q_buf[a, k]) + int(q_buf[b, k]) - int(q_buf[c, k]))) for k in range(3)]
                    for a, b, c in tri
                ],
                dtype=np.int64,
            )
            med = np.median(cands, axis=0)
            dists = np.linalg.norm(cands - med[None, :], axis=1)
            # Keep candidates within adaptive tolerance (median distance * 2.5 + 32)
            tol = max(32.0, float(np.median(dists)) * 2.5 + 32.0)
            keep = cands[dists <= tol]
            if len(keep):
                return (keep.sum(axis=0) + len(keep) // 2) // len(keep)
        acc = [
            sum(min(65535, max(0, int(q_buf[a, k]) + int(q_buf[b, k]) - int(q_buf[c, k]))) for a, b, c in tri)
            for k in range(3)
        ]
        return np.array([(s + len(tri) // 2) // len(tri) for s in acc], dtype=np.int64)
    nbrs = causal_nbrs[t]
    if nbrs:
        acc = [sum(int(q_buf[u, k]) for u in nbrs) for k in range(3)]
        return np.array([(s + len(nbrs) // 2) // len(nbrs) for s in acc], dtype=np.int64)
    if not island_reset and t > 0:
        p = int(parent[t]) if parent[t] >= 0 else int(order[t - 1])
        return q_buf[p].astype(np.int64)
    return np.zeros(3, dtype=np.int64)


def _triangle_basis_int(pa: np.ndarray, pb: np.ndarray, pc: np.ndarray) -> tuple[int, int, int]:
    """New Mechanism X helper: pick dominant normal axis (0/1/2) & sign from decoded triangle (a,b,c).
    Uses a pure integer axis-permutation / signed reflection (100% lossless & bit-exact across CPU/GPU)
    ordering axes by smallest normal projection -> (in-plane 1, in-plane 2, normal_axis).
    """
    e1 = pb.astype(np.int64) - pa.astype(np.int64)
    e2 = pc.astype(np.int64) - pa.astype(np.int64)
    cr = np.abs(np.cross(e1, e2))
    # Sort axes by ascending normal component magnitude so axis 2 is closest to surface normal
    perm = np.argsort(cr, kind="stable")
    return int(perm[0]), int(perm[1]), int(perm[2])


def encode_ns12_stream(
    mo: MeshOpt,
    pos: np.ndarray,
    faces: np.ndarray,
    pos_codec: int,
    order_name: str = "gate_f",
    outer_codec: int = OUTER_NONE,
    contract: int = CONTRACT_RENDER_EQUIV,
    subgroup_size: int = 16,
    page_size: int = 64,
    island_reset: bool = False,
    max_depth: int = 8,
    cmp_mode: bool = False,
) -> bytes:
    """Encode positions + index stream into a single self-contained NS12 container."""
    q, scale = quantize_q16(pos)
    n = len(q)
    f_u4 = np.ascontiguousarray(faces, dtype=np.uint32)

    # Encode index section first and ALWAYS derive topology from decoded F' (unless strict_corner or canonical)
    ib_sec = encode_index_section(mo, f_u4, n, contract)
    f_dec, _ = decode_index_section(mo, ib_sec)
    f_topo = f_dec if contract == CONTRACT_RENDER_EQUIV else f_u4
    # Note: for canonical order invariance on render_equiv, canonicalize f_dec if requested
    if order_name.endswith("_canon"):
        base_ord_name = order_name[:-6]
        f_topo = canonical_faces(f_dec)
    else:
        base_ord_name = order_name

    ord_id = ORDER_NAMES.index(base_ord_name)
    if base_ord_name in ("raw", "bfs_f", "gate_f"):
        adj, edge_tris = build_topology(n, f_topo)
        order = deterministic_order(n, f_topo, adj, edge_tris, base_ord_name)
    elif base_ord_name == "fetch":
        order = mo.fetch_order(f_topo, n)
        adj, edge_tris = build_topology(n, f_topo)
    elif base_ord_name == "cache_then_fetch":
        order = mo.cache_then_fetch_order(f_topo, n)
        adj, edge_tris = build_topology(n, f_topo)
    elif base_ord_name == "spatial_sort":
        order = mo.spatial_order(pos)
        adj, edge_tris = build_topology(n, f_topo)
    else:
        raise ValueError(order_name)

    extra_remap = b""
    if base_ord_name == "spatial_sort":
        # Must pay for the permutation if decoder cannot reconstruct it from F alone!
        extra_remap = outer_compress(order.astype("<u4").tobytes(), OUTER_ZLIB6)

    flags = (1 if island_reset else 0) << 3
    if order_name.endswith("_canon"):
        flags |= 1 << 4
    sections: dict[int, bytes] = {SEC_INDEX: ib_sec}

    if pos_codec == CODEC_RAW_Q16:
        pos_raw = q[order].tobytes()
        pos_sec = struct.pack("<BB2x", ord_id, 0) + extra_remap + outer_compress(pos_raw, outer_codec)
        sections[SEC_POS] = pos_sec
        return pack_ns12(n, len(f_u4), scale, contract, pos_codec, outer_codec, sections, 0, page_size, subgroup_size, flags)

    if pos_codec == CODEC_MESHOPT_V1:
        q8 = np.zeros((n, 4), dtype="<u2")
        q8[:, :3] = q[order]
        mo_blob = mo.encode_vertices(q8, level=3, version=1)
        pos_sec = struct.pack("<B3xI", ord_id, len(extra_remap)) + extra_remap + outer_compress(mo_blob, outer_codec)
        sections[SEC_POS] = pos_sec
        return pack_ns12(n, len(f_u4), scale, contract, pos_codec, outer_codec, sections, 0, page_size, subgroup_size, flags)

    if pos_codec == CODEC_LOCAL_AABB_RAW:
        blk_blob = pack_local_aabb_blocks(q[order], block=page_size)
        # Also write page table for direct random-access paging
        n_pages = (n + page_size - 1) // page_size
        pos_sec = outer_compress(blk_blob, outer_codec)
        # Store per-page offsets when outer_codec == OUTER_NONE
        if outer_codec == OUTER_NONE:
            flags |= 1
            pt = bytearray()
            pages_buf = bytearray()
            for p_id in range(n_pages):
                s0 = p_id * page_size
                s1 = min(n, s0 + page_size)
                pg = pack_local_aabb_blocks(q[order[s0:s1]], block=page_size)
                pt.extend(PAGE_ENTRY.pack(len(pages_buf), len(pg), s0, s1 - s0, 1, 0))
                pages_buf.extend(pg)
            sections[SEC_PAGE_TABLE] = bytes(pt)
            sections[SEC_POS] = struct.pack("<B3x", ord_id) + bytes(pages_buf)
        else:
            sections[SEC_POS] = struct.pack("<B3x", ord_id) + pos_sec
            n_pages = 0
        return pack_ns12(n, len(f_u4), scale, contract, pos_codec, outer_codec, sections, n_pages, page_size, subgroup_size, flags)

    if pos_codec in (CODEC_MPARA_SG, CODEC_MPARA_CMP_SG, CODEC_MPARA_PLANES, CODEC_TANGENT_FRAME_SG, CODEC_OUTLIER_SPLIT_SG):
        _, parent, causal_nbrs, vert_paras = precompute_causal_context(n, f_topo, adj, edge_tris, order)
        cmp_t = 1.0 if (cmp_mode or pos_codec == CODEC_MPARA_CMP_SG) else None
        zz = np.empty((n, 3), dtype="<u2")
        for t in range(n):
            pred = predict_step(q, t, order, parent, causal_nbrs, vert_paras, island_reset=island_reset, cmp_cos_thresh=cmp_t)
            err = q[order[t]].astype(np.int64) - pred
            if pos_codec == CODEC_TANGENT_FRAME_SG and vert_paras[t]:
                a, b, c_v = vert_paras[t][0]
                p0, p1, p2 = _triangle_basis_int(q[a], q[b], q[c_v])
                err = np.array([err[p0], err[p1], err[p2]], dtype=np.int64)
            zz[t] = zigzag_encode_u16(err)
        if pos_codec == CODEC_MPARA_PLANES:
            payload = pack_byte_planes(zz)
        elif pos_codec == CODEC_OUTLIER_SPLIT_SG:
            payload = pack_outlier_split_sg(zz, subgroup_size)
        else:
            payload = pack_subgroup_varint(zz, subgroup_size)
        pos_sec = struct.pack("<B3x", ord_id) + outer_compress(payload, outer_codec)
        sections[SEC_POS] = pos_sec
        return pack_ns12(n, len(f_u4), scale, contract, pos_codec, outer_codec, sections, 0, page_size, subgroup_size, flags)

    if pos_codec == CODEC_BOUNDED_MPARA_PAGES:
        # Paged bounded-depth parallel multi-parallelogram:
        # Each page of `page_size` vertices is 100% self-contained (zero cross-page references!)
        # and enforces max dependency depth <= max_depth by promoting deep vertices to local roots!
        flags |= 1
        rank = np.empty(n, dtype=np.int32)
        rank[order] = np.arange(n, dtype=np.int32)
        n_pages = (n + page_size - 1) // page_size
        # Precompute strictly intra-page causal parallelograms in a single O(n_faces) pass
        intra_paras_by_page: list[list[list[tuple[int, int, int]]]] = [
            [[] for _ in range(min(page_size, n - p_id * page_size))] for p_id in range(n_pages)
        ]
        for fi, (a, b, c_v) in enumerate(f_topo):
            a_i, b_i, c_i = int(a), int(b), int(c_v)
            ra, rb, rc = int(rank[a_i]), int(rank[b_i]), int(rank[c_i])
            pa, pb, pc = ra // page_size, rb // page_size, rc // page_size
            if pa != pb or pa != pc:
                continue
            s0_p = pa * page_size
            for rv, re1, re2, e1, e2 in (
                (ra, rb, rc, b_i, c_i),
                (rb, rc, ra, c_i, a_i),
                (rc, ra, rb, a_i, b_i),
            ):
                if re1 < rv and re2 < rv:
                    key = (e1, e2) if e1 < e2 else (e2, e1)
                    for nfi, opp in edge_tris[key]:
                        ropp = int(rank[opp])
                        if nfi != fi and s0_p <= ropp < rv:
                            intra_paras_by_page[pa][rv - s0_p].append((re1 - s0_p, re2 - s0_p, ropp - s0_p))

        pt = bytearray()
        pages_buf = bytearray()
        for p_id in range(n_pages):
            s0 = p_id * page_size
            s1 = min(n, s0 + page_size)
            m = s1 - s0
            local_verts = order[s0:s1]
            # Build strictly intra-page causal parallelogram/neighbor dependencies
            local_depths = np.ones(m, dtype=np.int32)
            local_modes = np.zeros(m, dtype=np.uint8)  # 0 = root (aabb delta), 1 = para1, 2 = mean_nbr
            local_deps = np.zeros((m, 3), dtype=np.uint16)  # up to 3 local vertex IDs in [0, m)
            # Local AABB min for root vertices inside page
            blk_q = q[local_verts]
            lo = blk_q.min(axis=0).astype("<u2")
            intra_paras = intra_paras_by_page[p_id]

            zz_page = np.empty((m, 3), dtype="<u2")
            for lt in range(m):
                v_glob = int(local_verts[lt])
                cands = intra_paras[lt]
                chosen = None
                # Pick parallelogram triple with shallowest depth <= max_depth - 1
                best_d = max_depth + 1
                for la, lb, lc in cands:
                    d_req = 1 + max(int(local_depths[la]), int(local_depths[lb]), int(local_depths[lc]))
                    if d_req <= max_depth and d_req < best_d:
                        best_d = d_req
                        chosen = (1, (la, lb, lc), d_req)
                if chosen is None:
                    # Try single causal intra-page 1-ring neighbor
                    lnbrs = [int(rank[u]) - s0 for u in adj[v_glob] if s0 <= int(rank[u]) < s0 + lt]
                    best_nd = max_depth + 1
                    for lu in lnbrs:
                        d_req = 1 + int(local_depths[lu])
                        if d_req <= max_depth and d_req < best_nd:
                            best_nd = d_req
                            chosen = (2, (lu, lu, lu), d_req)
                if chosen is None:
                    # Root vertex: predict from page local_min (unsigned positive delta -> zigzag)
                    local_modes[lt] = 0
                    local_depths[lt] = 1
                    local_deps[lt] = (0, 0, 0)
                    pred = lo.astype(np.int64)
                else:
                    md, (la, lb, lc), d_req = chosen
                    local_modes[lt] = md
                    local_depths[lt] = d_req
                    local_deps[lt] = (la, lb, lc)
                    if md == 1:
                        pred = np.clip(
                            blk_q[la].astype(np.int64) + blk_q[lb].astype(np.int64) - blk_q[lc].astype(np.int64),
                            0, 65535,
                        )
                    else:
                        pred = blk_q[la].astype(np.int64)
                zz_page[lt] = zigzag_encode_u16(blk_q[lt].astype(np.int64) - pred)

            # Pack page: 6B lo + 2B m + m*(1B mode + 3*1B local_deps if page_size<=256 else H) + SG16(zz_page)
            assert page_size <= 256, "Bounded page_size <= 256 uses compact 1B local vertex indices"
            meta_bytes = bytearray(lo.tobytes())
            meta_bytes.extend(struct.pack("<H", m))
            # Pack mode (2 bits) + dep indices (3 bytes) -> 4 bytes/vertex, or omit deps for roots!
            # Even cleaner & GPU-aligned: 4 bytes/vertex [mode, dep_a, dep_b, dep_c]
            dep_arr = np.column_stack([local_modes, local_deps.astype(np.uint8)]).astype(np.uint8)
            meta_bytes.extend(dep_arr.tobytes())
            sg_blob = pack_subgroup_varint(zz_page, subgroup_size)
            pg_blob = outer_compress(bytes(meta_bytes) + sg_blob, outer_codec)
            pt.extend(PAGE_ENTRY.pack(len(pages_buf), len(pg_blob), s0, m, int(local_depths.max()), 0))
            pages_buf.extend(pg_blob)

        sections[SEC_PAGE_TABLE] = bytes(pt)
        sections[SEC_POS] = struct.pack("<B3x", ord_id) + bytes(pages_buf)
        return pack_ns12(n, len(f_u4), scale, contract, pos_codec, outer_codec, sections, n_pages, page_size, subgroup_size, flags)

    raise ValueError(f"Unsupported pos_codec: {pos_codec}")


def decode_ns12_stream(mo: MeshOpt, blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode an NS12 container from bytes alone (no external F or reference)."""
    hdr, secs = parse_ns12(blob)
    if SEC_INDEX not in secs or SEC_POS not in secs:
        raise ValueError("Missing required index or position section")
    n = hdr["n_verts"]
    n_faces = hdr["n_faces"]
    contract = hdr["contract"]
    pos_codec = hdr["pos_codec"]
    outer_codec = hdr["outer_codec"]
    page_size = hdr["page_size"]
    sg_size = hdr["subgroup_size"]
    flags = hdr["flags"]
    island_reset = bool((flags >> 3) & 1)
    use_canon = bool((flags >> 4) & 1)

    faces, idx_contract = decode_index_section(mo, secs[SEC_INDEX])
    if len(faces) != n_faces:
        raise ValueError("Face count mismatch")
    f_topo = canonical_faces(faces) if (use_canon and contract == CONTRACT_RENDER_EQUIV) else faces

    pos_sec = secs[SEC_POS]
    ord_id = pos_sec[0]
    base_ord_name = ORDER_NAMES[ord_id]

    if base_ord_name in ("raw", "bfs_f", "gate_f"):
        adj, edge_tris = build_topology(n, f_topo)
        order = deterministic_order(n, f_topo, adj, edge_tris, base_ord_name)
    elif base_ord_name == "fetch":
        order = mo.fetch_order(f_topo, n)
        adj, edge_tris = build_topology(n, f_topo)
    elif base_ord_name == "cache_then_fetch":
        order = mo.cache_then_fetch_order(f_topo, n)
        adj, edge_tris = build_topology(n, f_topo)
    elif base_ord_name == "spatial_sort":
        adj, edge_tris = build_topology(n, f_topo)
        order = None  # read from remap
    else:
        raise ValueError(base_ord_name)

    q = np.empty((n, 3), dtype="<u2")
    if pos_codec == CODEC_RAW_Q16:
        raw_p = outer_decompress(pos_sec[4:], outer_codec)
        q[order] = np.frombuffer(raw_p, "<u2").reshape(n, 3)
    elif pos_codec == CODEC_MESHOPT_V1:
        (remap_len,) = struct.unpack_from("<I", pos_sec, 4)
        off = 8
        if base_ord_name == "spatial_sort":
            order = np.frombuffer(outer_decompress(pos_sec[off : off + remap_len], OUTER_ZLIB6), "<u4").astype(np.int32)
            off += remap_len
        raw_mo = outer_decompress(pos_sec[off:], outer_codec)
        dec8 = mo.decode_vertices(raw_mo, n, 8).view("<u2")
        q[order] = dec8[:, :3]
    elif pos_codec == CODEC_LOCAL_AABB_RAW:
        if SEC_PAGE_TABLE in secs and outer_codec == OUTER_NONE:
            pt = secs[SEC_PAGE_TABLE]
            buf = pos_sec[4:]
            for p_id in range(hdr["n_pages"]):
                p_off, p_len, v0, vc, _md, _pf = PAGE_ENTRY.unpack_from(pt, p_id * PAGE_ENTRY.size)
                q[order[v0 : v0 + vc]] = unpack_local_aabb_blocks(buf[p_off : p_off + p_len], vc, block=page_size)
        else:
            raw_blk = outer_decompress(pos_sec[4:], outer_codec)
            q[order] = unpack_local_aabb_blocks(raw_blk, n, block=page_size)
    elif pos_codec in (CODEC_MPARA_SG, CODEC_MPARA_CMP_SG, CODEC_MPARA_PLANES, CODEC_TANGENT_FRAME_SG, CODEC_OUTLIER_SPLIT_SG):
        payload = outer_decompress(pos_sec[4:], outer_codec)
        if pos_codec == CODEC_MPARA_PLANES:
            zz = unpack_byte_planes(payload, n)
        elif pos_codec == CODEC_OUTLIER_SPLIT_SG:
            zz = unpack_outlier_split_sg(payload, n, sg_size)
        else:
            zz = unpack_subgroup_varint(payload, n, sg_size)
        _, parent, causal_nbrs, vert_paras = precompute_causal_context(n, f_topo, adj, edge_tris, order)
        cmp_t = 1.0 if pos_codec == CODEC_MPARA_CMP_SG else None
        s_err = zigzag_decode_i64(zz)
        for t in range(n):
            pred = predict_step(q, t, order, parent, causal_nbrs, vert_paras, island_reset=island_reset, cmp_cos_thresh=cmp_t)
            err = s_err[t]
            if pos_codec == CODEC_TANGENT_FRAME_SG and vert_paras[t]:
                a, b, c_v = vert_paras[t][0]
                p0, p1, p2 = _triangle_basis_int(q[a], q[b], q[c_v])
                unp = np.empty(3, dtype=np.int64)
                unp[p0], unp[p1], unp[p2] = err[0], err[1], err[2]
                err = unp
            q[order[t]] = ((pred + err) & 0xFFFF).astype("<u2")
    elif pos_codec == CODEC_BOUNDED_MPARA_PAGES:
        pt = secs[SEC_PAGE_TABLE]
        buf = pos_sec[4:]
        for p_id in range(hdr["n_pages"]):
            p_off, p_len, v0, vc, _md, _pf = PAGE_ENTRY.unpack_from(pt, p_id * PAGE_ENTRY.size)
            pg_raw = outer_decompress(buf[p_off : p_off + p_len], outer_codec)
            lo = np.frombuffer(pg_raw, "<u2", 3, 0).astype(np.int64)
            (m,) = struct.unpack_from("<H", pg_raw, 6)
            assert m == vc
            dep_off = 8
            dep_arr = np.frombuffer(pg_raw, dtype=np.uint8, count=m * 4, offset=dep_off).reshape(m, 4)
            zz_pg = unpack_subgroup_varint(pg_raw[dep_off + m * 4 :], m, sg_size)
            s_pg = zigzag_decode_i64(zz_pg)
            blk_q = np.empty((m, 3), dtype=np.int64)
            for lt in range(m):
                md, la, lb, lc = map(int, dep_arr[lt])
                if md == 0:
                    pred = lo
                elif md == 1:
                    pred = np.clip(blk_q[la] + blk_q[lb] - blk_q[lc], 0, 65535)
                elif md == 2:
                    pred = blk_q[la]
                else:
                    raise ValueError(f"Bad local dep mode {md}")
                blk_q[lt] = (pred + s_pg[lt]) & 0xFFFF
            q[order[v0 : v0 + vc]] = blk_q.astype("<u2")
    else:
        raise ValueError(f"Unsupported pos_codec: {pos_codec}")

    return q, hdr["scale"], faces, hdr
