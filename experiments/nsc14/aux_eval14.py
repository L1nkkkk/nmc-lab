"""Measure actual aux BC4/BC7+zstd compression sensitivity for Whirlwind-4K and other assets,
and produce apples-to-apples comparisons against NSC 13 strongest RouteA/RouteB/RouteC/RouteD.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import zstandard as zstd
import ispc_texcomp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec14


def compress_aux_bc(n14_path: Path, comp_level: int = 9):
    """Re-encode raw aux images inside an .n14/.e14 archive to BC4 (L) / BC7 (RGB/RGBA) + zstd."""
    hdr, chunks = codec14.unpack(n14_path) if n14_path.suffix == ".n14" else (None, None)
    aux_dict = chunks["aux"] if isinstance(chunks.get("aux"), dict) else {}
    rows = []
    comp = zstd.ZstdCompressor(level=comp_level)
    raw_sum = 0
    bc_zstd_sum = 0
    t0 = time.perf_counter()
    for k, arr in aux_dict.items():
        raw_b = len(arr)
        raw_sum += raw_b
        pil = Image.open(io.BytesIO(arr.tobytes()))
        mode = pil.mode
        w, h = pil.size
        if mode == "L":
            # BC4 single-channel 4-bpp (0.5 B/px)
            # The BC4 compressor expects exactly one byte per pixel.
            gray = np.ascontiguousarray(np.asarray(pil, dtype=np.uint8))
            surf = ispc_texcomp.RGBASurface(gray.tobytes(), w, h, w)
            bc = ispc_texcomp.compress_blocks_bc4(surf)
            fmt = "BC4"
        else:
            rgba = np.ascontiguousarray(np.asarray(pil.convert("RGBA"), dtype=np.uint8))
            surf = ispc_texcomp.RGBASurface(rgba.tobytes(), w, h, w * 4)
            profile = "alpha_veryfast" if np.min(rgba[:, :, 3]) < 255 else "veryfast"
            bc = ispc_texcomp.compress_blocks_bc7(surf, ispc_texcomp.BC7EncSettings.from_profile(profile))
            fmt = "BC7"
        bc_z = comp.compress(bytes(bc))
        bc_zstd_sum += len(bc_z)
        rows.append({
            "key": k, "orig_mode": mode, "w": w, "h": h, "fmt": fmt,
            "orig_png_B": raw_b, "bc_raw_B": len(bc), "bc_zstd_B": len(bc_z),
        })
    elapsed = time.perf_counter() - t0
    return rows, raw_sum, bc_zstd_sum, elapsed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rows, raw_s, bc_s, sec = compress_aux_bc(Path(args.archive))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Aux BC audit ({len(rows)} imgs, {sec:.2f}s): raw_png={raw_s:,} B -> bc_zstd={bc_s:,} B (saved {raw_s - bc_s:,} B, ratio={bc_s / max(raw_s,1):.3f})")


if __name__ == "__main__":
    main()
