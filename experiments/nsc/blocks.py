"""NSC11 position-only pilot. Decoding uses no PyTorch, input assets or weights."""

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

MODES = ("plain", "byte_planes", "delta", "xor", "linear")
HEADER = struct.Struct("<4sIHH6f")
RECORD = struct.Struct("<BH")


def quantize(v):
    low = v.min(0)
    step = np.maximum(np.ptp(v, axis=0), 1e-12) / 65535
    q = np.rint((v - low) / step).clip(0, 65535).astype("<u2")
    return q, np.concatenate([low, step]).astype("<f4")


def encode_block(q, mode, level):
    if mode == 0:
        data = q.tobytes()
    else:
        x = q.astype(np.int32)
        prev = np.vstack([np.zeros((1, 3), "i"), x[:-1]])
        if mode == 3:
            x = x ^ prev
        elif mode in (2, 4):
            x = x - prev
            if mode == 4:
                x[1:] = x[1:] - x[:-1]
            signed = (x + 32768) % 65536 - 32768
            x = (signed << 1) ^ (signed >> 15)
        elif mode != 1:
            raise ValueError(mode)
        data = x.astype("<u2").view("u1").reshape(-1, 6).T.tobytes()
    return zlib.compress(data, level)


def encode(q, scale, block, modes, level):
    count = (len(q) + block - 1) // block
    if len(modes) != count:
        raise ValueError("Incorrect number of decisions")
    out = bytearray(HEADER.pack(b"NS11", len(q), block, 16, *scale))
    for j, mode in enumerate(modes):
        data = encode_block(q[j * block : (j + 1) * block], int(mode), level)
        out.extend(RECORD.pack(int(mode), len(data)))
        out.extend(data)
    return bytes(out)


def decode(blob):
    magic, n, block, bits, *scale = HEADER.unpack_from(blob)
    if magic != b"NS11" or not 1 <= n <= 10_000_000 or bits != 16 or not 1 <= block <= 4096:
        raise ValueError("Bad header")
    offset = HEADER.size
    out = []
    for i in range(0, n, block):
        size = min(n - i, block)
        mode, length = RECORD.unpack_from(blob, offset)
        offset += RECORD.size
        if mode >= len(MODES) or offset + length > len(blob):
            raise ValueError("Bad block")
        decomp = zlib.decompressobj()
        raw = decomp.decompress(blob[offset : offset + length], size * 6 + 1)
        offset += length
        if len(raw) != size * 6 or not decomp.eof or decomp.unused_data:
            raise ValueError("Invalid decoded length")
        if mode == 0:
            x = np.frombuffer(raw, "<u2").reshape(size, 3)
        else:
            x = np.frombuffer(raw, "u1").reshape(6, size).T.copy().view("<u2").astype("i8")
            if mode == 3:
                x = np.bitwise_xor.accumulate(x, axis=0)
            if mode in (2, 4):
                x = (x >> 1) ^ -(x & 1)
                x = np.cumsum(x, axis=0)
                if mode == 4:
                    x = np.cumsum(x, axis=0)
            x = x.astype("<u2")
        out.append(x)
    if offset != len(blob):
        raise ValueError("Unexpected trailing data")
    return np.vstack(out), np.array(scale, "<f4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    q, s = decode(args.input.read_bytes())
    with args.output.open("xb") as f:
        np.savez(f, quantized=q, scale=s, positions=q * s[3:] + s[:3])
