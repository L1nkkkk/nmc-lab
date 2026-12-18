"""Uniform XYZ baseline. The bitstream contains only positions, in input vertex order."""

import argparse
import struct
from pathlib import Path

import numpy as np

# Magic, number of vertices, bits per axis, 3 padding bytes, lower corner, extent.
HEADER = struct.Struct("<4sIB3x6d")
MAGIC = b"QPS1"


def stream_size(n: int, bits: int) -> int:
    if not (0 < n <= 0xFFFFFFFF and 1 <= bits <= 16):
        raise ValueError("Expected positive uint32 vertex count and 1..16 bits per axis")
    return HEADER.size + (3 * n * bits + 7) // 8


def encode(positions, faces, bits: int) -> bytes:
    """Fit ranges to referenced positions. Unreferenced vertices may clip."""
    from mesh_eval import validate

    v, f = validate((positions, faces))
    stream_size(len(v), bits)
    surface = v[np.unique(f)]
    lo = surface.min(axis=0)
    span = np.ptp(surface, axis=0)
    if not np.isfinite(span).all():
        raise ValueError("Nonfinite axis extent")
    levels = (1 << bits) - 1
    normalized = np.divide(v - lo, span, out=np.zeros_like(v), where=span > 0)
    q = np.rint(normalized.clip(0, 1) * levels).astype(np.uint16).ravel()
    shifts = np.arange(bits, dtype=np.uint16)
    payload = np.packbits(((q[:, None] >> shifts) & 1).astype(np.uint8), bitorder="little")
    return HEADER.pack(MAGIC, len(v), bits, *lo, *span) + payload.tobytes()


def decode(blob: bytes) -> np.ndarray:
    if len(blob) < HEADER.size:
        raise ValueError("Truncated QPS1 header")
    magic, n, bits, *bounds = HEADER.unpack_from(blob)
    if magic != MAGIC or len(blob) != stream_size(n, bits):
        raise ValueError("Invalid QPS1 magic or length")
    lo, span = np.asarray(bounds, dtype=np.float64).reshape(2, 3)
    if not np.isfinite(bounds).all() or (span < 0).any() or not np.isfinite(lo + span).all():
        raise ValueError("Invalid QPS1 bounds")
    payload = np.frombuffer(blob, dtype=np.uint8, offset=HEADER.size)
    packed = np.unpackbits(payload, count=n * 3 * bits, bitorder="little").reshape(-1, bits)
    q = (packed @ (1 << np.arange(bits, dtype=np.uint32))).reshape(n, 3)
    return lo + q / ((1 << bits) - 1) * span


def main():
    from mesh_eval import load, validate

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Triangle mesh or NPZ containing V and F")
    cli.add_argument("--bits", type=int, default=12)
    cli.add_argument(
        "--out", type=Path, required=True, help="New directory for the stream and decoded NPZ"
    )
    args = cli.parse_args()
    v, f = validate(load(args.source))
    blob = encode(v, f, args.bits)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "positions.qpos"
    path.write_bytes(blob)
    # Only the face array is carried over from the source.
    np.savez(args.out / "decoded.npz", V=decode(path.read_bytes()), F=f)
    print(
        f"{len(v)} vertices, {len(blob)} position bytes including header, "
        f"{8 * len(blob) / len(v):.4f} bits/vertex. Indices and attributes excluded."
    )


if __name__ == "__main__":
    main()
