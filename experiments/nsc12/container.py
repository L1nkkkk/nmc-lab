"""NSC 12 versioned self-contained binary container (NS12) with encode, decode, inspect, verify."""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lz4.frame
import numpy as np
import zstandard as zstd

from mesh_ops import MeshOpt, canonical_faces, dequantize_q16, quantize_q16

MAGIC = b"NS12"
VERSION = 1
HEADER_FMT = struct.Struct("<4sBBHBBIIIHH6f")  # 52 bytes
SEC_DIR_HDR = struct.Struct("<B3x")
SEC_ENTRY = struct.Struct("<B3xII")  # 12 bytes
PAGE_ENTRY = struct.Struct("<IIIHBB")  # 16 bytes

CONTRACT_RENDER_EQUIV = 0
CONTRACT_STRICT_CORNER = 1

OUTER_NONE = 0
OUTER_ZLIB6 = 1
OUTER_ZSTD = 2
OUTER_LZ4 = 3
OUTER_NAMES = {0: "none", 1: "zlib6", 2: "zstd", 3: "lz4"}

SEC_INDEX = 1
SEC_POS = 2
SEC_PAGE_TABLE = 3
SEC_ATTR = 4
SEC_MODEL = 5
SEC_TEX = 6

SEC_NAMES = {
    SEC_INDEX: "index",
    SEC_POS: "position",
    SEC_PAGE_TABLE: "page_table",
    SEC_ATTR: "attributes",
    SEC_MODEL: "model_tables",
    SEC_TEX: "textures",
}


def outer_compress(data: bytes, outer_id: int) -> bytes:
    if outer_id == OUTER_NONE:
        return data
    if outer_id == OUTER_ZLIB6:
        return zlib.compress(data, 6)
    if outer_id == OUTER_ZSTD:
        return zstd.ZstdCompressor(level=9).compress(data)
    if outer_id == OUTER_LZ4:
        return lz4.frame.compress(data)
    raise ValueError(f"Unknown outer codec: {outer_id}")


def outer_decompress(data: bytes, outer_id: int) -> bytes:
    if outer_id == OUTER_NONE:
        return data
    if outer_id == OUTER_ZLIB6:
        return zlib.decompress(data)
    if outer_id == OUTER_ZSTD:
        return zstd.ZstdDecompressor().decompress(data)
    if outer_id == OUTER_LZ4:
        return lz4.frame.decompress(data)
    raise ValueError(f"Unknown outer codec: {outer_id}")


def encode_index_section(mo: MeshOpt, faces: np.ndarray, n_verts: int, contract: int) -> bytes:
    """Encode triangle index buffer under either render_equiv or strict_corner contract."""
    f = np.ascontiguousarray(faces, dtype=np.uint32)
    n_faces = len(f)
    ib = mo.encode_indices(f, n_verts)
    if contract == CONTRACT_RENDER_EQUIV:
        return struct.pack("<IB3x", n_faces, 0) + ib
    if contract == CONTRACT_STRICT_CORNER:
        # Decode meshopt index stream to discover cyclic rotation shift (0, 1, or 2) per face
        rec = mo.decode_indices(ib, n_faces)
        shifts = np.empty(n_faces, dtype=np.uint8)
        found = np.zeros(n_faces, dtype=bool)
        for s in (0, 1, 2):
            m = np.all(np.roll(rec, -s, axis=1) == f, axis=1)
            shifts[m & ~found] = s
            found |= m
        if not np.all(found):
            raise RuntimeError("Index roundtrip shifted faces beyond cyclic rotation")
        # Pack 4 shifts (2 bits each) per byte + zlib6
        pad = (-n_faces) & 3
        s_pad = np.concatenate([shifts, np.zeros(pad, dtype=np.uint8)]).reshape(-1, 4)
        packed = (s_pad[:, 0] | (s_pad[:, 1] << 2) | (s_pad[:, 2] << 4) | (s_pad[:, 3] << 6)).tobytes()
        rot_blob = zlib.compress(packed, 6)
        return struct.pack("<IB3xI", n_faces, 1, len(ib)) + ib + rot_blob
    raise ValueError(f"Unknown contract: {contract}")


def decode_index_section(mo: MeshOpt, sec: bytes) -> tuple[np.ndarray, int]:
    if len(sec) < 8:
        raise ValueError("Truncated index section")
    n_faces, mode = struct.unpack_from("<IB", sec, 0)
    if mode == 0:
        f = mo.decode_indices(sec[8:], n_faces)
        return f, CONTRACT_RENDER_EQUIV
    if mode == 1:
        if len(sec) < 12:
            raise ValueError("Truncated strict index section")
        (ib_len,) = struct.unpack_from("<I", sec, 8)
        if 12 + ib_len > len(sec):
            raise ValueError("Out-of-bounds index buffer length")
        rec = mo.decode_indices(sec[12 : 12 + ib_len], n_faces)
        packed = np.frombuffer(zlib.decompress(sec[12 + ib_len :]), dtype=np.uint8)
        shifts = np.empty(len(packed) * 4, dtype=np.uint8)
        for k in range(4):
            shifts[k::4] = (packed >> (2 * k)) & 3
        shifts = shifts[:n_faces]
        out = rec.copy()
        for s in (1, 2):
            m = shifts == s
            if np.any(m):
                out[m] = np.roll(rec[m], -s, axis=1)
        return np.ascontiguousarray(out), CONTRACT_STRICT_CORNER
    raise ValueError(f"Unknown index mode: {mode}")


@dataclass
class NS12Breakdown:
    total_B: int
    header_dir_B: int
    sections_B: dict[str, int]
    contract: int
    pos_codec: int
    outer_codec: int
    n_verts: int
    n_faces: int
    n_pages: int
    sha256: str


def pack_ns12(
    n_verts: int,
    n_faces: int,
    scale: np.ndarray,
    contract: int,
    pos_codec: int,
    outer_codec: int,
    sections: dict[int, bytes],
    n_pages: int = 0,
    page_size: int = 0,
    subgroup_size: int = 16,
    flags: int = 0,
) -> bytes:
    ordered_ids = sorted(sections.keys())
    n_sec = len(ordered_ids)
    dir_start = HEADER_FMT.size + SEC_DIR_HDR.size
    data_start = dir_start + n_sec * SEC_ENTRY.size

    hdr = HEADER_FMT.pack(
        MAGIC, VERSION, contract, pos_codec, outer_codec, flags,
        n_verts, n_faces, n_pages, page_size, subgroup_size, *scale.tolist(),
    )
    out = bytearray(hdr)
    out.extend(SEC_DIR_HDR.pack(n_sec))
    cur_off = data_start
    entries = bytearray()
    payloads = bytearray()
    for sid in ordered_ids:
        blob = sections[sid]
        entries.extend(SEC_ENTRY.pack(sid, cur_off, len(blob)))
        payloads.extend(blob)
        cur_off += len(blob)
    out.extend(entries)
    out.extend(payloads)
    return bytes(out)


def parse_ns12(blob: bytes) -> tuple[dict[str, Any], dict[int, bytes]]:
    if len(blob) < HEADER_FMT.size + SEC_DIR_HDR.size:
        raise ValueError("Truncated NS12 header")
    magic, ver, contract, pos_codec, outer_codec, flags, n_v, n_f, n_pages, pg_sz, sg_sz, *sc = HEADER_FMT.unpack_from(blob, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"Invalid NS12 magic/version: {magic!r} v{ver}")
    if contract not in (CONTRACT_RENDER_EQUIV, CONTRACT_STRICT_CORNER):
        raise ValueError(f"Invalid contract: {contract}")
    (n_sec,) = SEC_DIR_HDR.unpack_from(blob, HEADER_FMT.size)
    dir_off = HEADER_FMT.size + SEC_DIR_HDR.size
    if dir_off + n_sec * SEC_ENTRY.size > len(blob):
        raise ValueError("Truncated NS12 section directory")
    sections: dict[int, bytes] = {}
    max_end = dir_off + n_sec * SEC_ENTRY.size
    for i in range(n_sec):
        sid, off, length = SEC_ENTRY.unpack_from(blob, dir_off + i * SEC_ENTRY.size)
        if off < dir_off + n_sec * SEC_ENTRY.size or off + length > len(blob) or sid in sections:
            raise ValueError(f"Corrupt or out-of-bounds section entry {sid} ({off}+{length} > {len(blob)})")
        sections[sid] = blob[off : off + length]
        max_end = max(max_end, off + length)
    if max_end != len(blob):
        raise ValueError(f"Trailing or gap bytes in NS12 container: {max_end} != {len(blob)}")
    hdr = {
        "version": ver,
        "contract": contract,
        "pos_codec": pos_codec,
        "outer_codec": outer_codec,
        "flags": flags,
        "n_verts": n_v,
        "n_faces": n_f,
        "n_pages": n_pages,
        "page_size": pg_sz,
        "subgroup_size": sg_sz,
        "scale": np.array(sc, dtype="<f4"),
    }
    return hdr, sections


def inspect_ns12(blob: bytes) -> NS12Breakdown:
    hdr, secs = parse_ns12(blob)
    header_dir = HEADER_FMT.size + SEC_DIR_HDR.size + len(secs) * SEC_ENTRY.size
    sec_sizes = {SEC_NAMES.get(k, f"sec_{k}"): len(v) for k, v in secs.items()}
    return NS12Breakdown(
        total_B=len(blob),
        header_dir_B=header_dir,
        sections_B=sec_sizes,
        contract=hdr["contract"],
        pos_codec=hdr["pos_codec"],
        outer_codec=hdr["outer_codec"],
        n_verts=hdr["n_verts"],
        n_faces=hdr["n_faces"],
        n_pages=hdr["n_pages"],
        sha256=hashlib.sha256(blob).hexdigest(),
    )
