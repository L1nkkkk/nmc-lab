"""Route A (Native Hardware BC7/BC5/BC4 & ASTC) and Route B/C (CUDA-trained B0 Dual-Chain FNTC + Refit FP16)."""

from __future__ import annotations

import math
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import ispc_texcomp as it
import numpy as np
import texture2ddecoder as td
import torch
import torch.nn as nn
import torch.nn.functional as F
import zstandard as zstd
from PIL import Image

import glb_scene as GS

ASTCENC_EXE = Path(r"C:\Users\Link\Dev\ntcLab\tools\astcenc\astcenc-5.3.0-windows-x64\bin\astcenc-avx2.exe")


def _zstd_c(data: bytes, level: int = 9) -> bytes:
    return zstd.ZstdCompressor(level=level).compress(data)


def _zstd_d(blob: bytes) -> bytes:
    return zstd.ZstdDecompressor().decompress(blob)


# --------------------------------------------------------------------------------------
# 1. Hardware Block Codecs (ISPC BC7/BC5/BC4 + Official astcenc ASTC)
# --------------------------------------------------------------------------------------

def encode_bc7(rgba_u8: np.ndarray, profile: str = "fast") -> bytes:
    """Encode (H, W, 4) uint8 to BC7 blocks using ispc_texcomp."""
    H, W, C = rgba_u8.shape
    assert C == 4 and rgba_u8.dtype == np.uint8
    pad_h = (-H) % 4
    pad_w = (-W) % 4
    arr = np.pad(rgba_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge") if (pad_h or pad_w) else np.ascontiguousarray(rgba_u8)
    preset = "alpha_" + ("fast" if profile == "rotate" else profile)
    settings = it.BC7EncSettings.from_profile(preset)
    if profile == "rotate":
        settings.mode45_channel0 = 0
    surf = it.RGBASurface(arr.tobytes(), arr.shape[1], arr.shape[0], arr.shape[1] * 4)
    return it.compress_blocks_bc7(surf, settings)


def decode_bc7(blob: bytes, width: int, height: int) -> np.ndarray:
    bw = (width + 3) // 4
    bh = (height + 3) // 4
    assert len(blob) == 16 * bw * bh
    raw = td.decode_bc7(blob, bw * 4, bh * 4)
    # texture2ddecoder returns BGRA
    return np.frombuffer(raw, np.uint8).reshape(bh * 4, bw * 4, 4)[:height, :width, [2, 1, 0, 3]].copy()


def encode_bc5(rg_u8: np.ndarray) -> bytes:
    H, W, C = rg_u8.shape
    assert C == 2 and rg_u8.dtype == np.uint8
    pad_h = (-H) % 4
    pad_w = (-W) % 4
    arr = np.pad(rg_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge") if (pad_h or pad_w) else np.ascontiguousarray(rg_u8)
    surf = it.RGBASurface(arr.tobytes(), arr.shape[1], arr.shape[0], arr.shape[1] * 2)
    return it.compress_blocks_bc5(surf)


def decode_bc5(blob: bytes, width: int, height: int) -> np.ndarray:
    bw = (width + 3) // 4
    bh = (height + 3) // 4
    raw = td.decode_bc5(blob, bw * 4, bh * 4)
    return np.frombuffer(raw, np.uint8).reshape(bh * 4, bw * 4, 4)[:height, :width, [2, 1]].copy()


def encode_bc4(r_u8: np.ndarray) -> bytes:
    H, W = r_u8.shape[:2]
    r2 = r_u8[..., 0] if r_u8.ndim == 3 else r_u8
    pad_h = (-H) % 4
    pad_w = (-W) % 4
    arr = np.pad(r2, ((0, pad_h), (0, pad_w)), mode="edge") if (pad_h or pad_w) else np.ascontiguousarray(r2)
    surf = it.RGBASurface(arr.tobytes(), arr.shape[1], arr.shape[0], arr.shape[1])
    return it.compress_blocks_bc4(surf)


def encode_astc(rgba_u8: np.ndarray, block: str = "6x6", quality: str = "fast") -> bytes:
    """Offline ASTC compression via astcenc-avx2.exe (mobile target size/quality reference)."""
    assert ASTCENC_EXE.is_file(), f"Missing astcenc at {ASTCENC_EXE}"
    with tempfile.TemporaryDirectory() as td_dir:
        in_p = Path(td_dir) / "in.png"
        out_p = Path(td_dir) / "out.astc"
        Image.fromarray(rgba_u8, "RGBA").save(in_p)
        subprocess.run([str(ASTCENC_EXE), "-cl", str(in_p), str(out_p), block, f"-{quality}", "-silent"], check=True)
        return out_p.read_bytes()


def decode_astc(blob: bytes) -> np.ndarray:
    assert blob[:4] == b"\x13\xab\xa1\x5c"
    _bx, _by, _bz = blob[4], blob[5], blob[6]
    w = int.from_bytes(blob[7:10], "little")
    h = int.from_bytes(blob[10:13], "little")
    raw = td.decode_astc(blob[16:], w, h, _bx, _by)
    return np.frombuffer(raw, np.uint8).reshape(h, w, 4)[:, :, [2, 1, 0, 3]].copy()


# --------------------------------------------------------------------------------------
# 2. Mipmap Pyramid & Texture Quality Evaluator
# --------------------------------------------------------------------------------------

def build_rgba_mip_chain(img_u8: np.ndarray, is_srgb: bool = False, is_normal: bool = False, min_size: int = 4) -> list[np.ndarray]:
    """Deterministic RGBA/RG mip pyramid matching sRGB/linear/vector-normal semantics."""
    cur = img_u8.copy()
    mips = [cur]
    while cur.shape[0] > min_size and cur.shape[1] > min_size:
        h2, w2 = cur.shape[0] // 2, cur.shape[1] // 2
        if is_normal:
            nx = (cur[..., 0].astype(np.float32) / 255.0) * 2.0 - 1.0
            ny = (cur[..., 1].astype(np.float32) / 255.0) * 2.0 - 1.0
            nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
            v = np.stack([nx, ny, nz], axis=-1).reshape(h2, 2, w2, 2, 3).mean(axis=(1, 3))
            v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
            nxt = np.zeros((h2, w2, cur.shape[2]), dtype=np.uint8)
            nxt[..., :2] = np.rint(((v[..., :2] + 1.0) * 0.5) * 255.0).clip(0, 255).astype(np.uint8)
            if cur.shape[2] == 4:
                nxt[..., 3] = 255
        elif is_srgb:
            lin = GS.srgb_to_linear(cur[..., :3].astype(np.float32) / 255.0)
            ds = lin.reshape(h2, 2, w2, 2, 3).mean(axis=(1, 3))
            nxt = np.zeros((h2, w2, cur.shape[2]), dtype=np.uint8)
            nxt[..., :3] = np.rint(GS.linear_to_srgb(ds) * 255.0).clip(0, 255).astype(np.uint8)
            if cur.shape[2] == 4:
                nxt[..., 3] = np.rint(cur[..., 3].astype(np.float32).reshape(h2, 2, w2, 2).mean(axis=(1, 3))).astype(np.uint8)
        else:
            nxt = np.rint(cur.astype(np.float32).reshape(h2, 2, w2, 2, cur.shape[2]).mean(axis=(1, 3))).clip(0, 255).astype(np.uint8)
        mips.append(nxt)
        cur = nxt
    return mips


def evaluate_8ch_slot_metrics(ref_u8: np.ndarray, dec_u8: np.ndarray) -> dict[str, float]:
    r = ref_u8.astype(np.float32) / 255.0
    d = dec_u8.astype(np.float32) / 255.0
    mse_8 = float(np.mean((r - d) ** 2))
    mse_rgb = float(np.mean((r[..., :3] - d[..., :3]) ** 2))
    mse_orm = float(np.mean((r[..., [3, 6, 7]] - d[..., [3, 6, 7]]) ** 2))

    def _to_n3(xy):
        nx = xy[..., 0] * 2.0 - 1.0
        ny = xy[..., 1] * 2.0 - 1.0
        nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
        v3 = np.stack([nx, ny, nz], axis=-1)
        return v3 / np.maximum(np.linalg.norm(v3, axis=-1, keepdims=True), 1e-8)

    n_r = _to_n3(r[..., 4:6]).reshape(-1, 3)
    n_d = _to_n3(d[..., 4:6]).reshape(-1, 3)
    ang = np.degrees(np.arccos(np.clip((n_r * n_d).sum(axis=1), -1.0, 1.0)))
    return {
        "psnr_8ch_db": round(10.0 * math.log10(1.0 / max(mse_8, 1e-10)), 3),
        "psnr_rgb_db": round(10.0 * math.log10(1.0 / max(mse_rgb, 1e-10)), 3),
        "psnr_orm_db": round(10.0 * math.log10(1.0 / max(mse_orm, 1e-10)), 3),
        "norm_p95_deg": round(float(np.percentile(ang, 95)), 3),
    }


# --------------------------------------------------------------------------------------
# 3. Route A: Native Hardware Block Compression Per Channel (BC7 Albedo/ORM + BC5 Normal)
# --------------------------------------------------------------------------------------

def encode_route_a_slot(target_8ch_u8: np.ndarray, bc7_profile: str = "fast") -> dict[str, Any]:
    H, W, _ = target_8ch_u8.shape
    base_rgba = np.concatenate([target_8ch_u8[..., :3], np.full((H, W, 1), 255, np.uint8)], axis=-1)
    orm_rgba = np.stack([target_8ch_u8[..., 3], target_8ch_u8[..., 6], target_8ch_u8[..., 7], np.full((H, W), 255, np.uint8)], axis=-1)
    nrm_rg = target_8ch_u8[..., 4:6]

    mips_b = build_rgba_mip_chain(base_rgba, is_srgb=True)
    mips_o = build_rgba_mip_chain(orm_rgba, is_srgb=False)
    mips_n = build_rgba_mip_chain(nrm_rg, is_normal=True)

    b_bc7 = [encode_bc7(m, profile=bc7_profile) for m in mips_b]
    o_bc7 = [encode_bc7(m, profile=bc7_profile) for m in mips_o]
    n_bc5 = [encode_bc5(m) for m in mips_n]

    raw_vram_B = sum(len(x) for x in b_bc7) + sum(len(x) for x in o_bc7) + sum(len(x) for x in n_bc5)
    packed_blob = b"".join(b_bc7) + b"".join(o_bc7) + b"".join(n_bc5)
    zstd_B = len(_zstd_c(packed_blob, level=9))

    # Exact level-0 decode & quality
    d_base = decode_bc7(b_bc7[0], W, H)
    d_orm = decode_bc7(o_bc7[0], W, H)
    d_nrm = decode_bc5(n_bc5[0], W, H)
    dec_8ch = np.zeros_like(target_8ch_u8)
    dec_8ch[..., :3] = d_base[..., :3]
    dec_8ch[..., 3] = d_orm[..., 0]
    dec_8ch[..., 4:6] = d_nrm[..., :2]
    dec_8ch[..., 6] = d_orm[..., 1]
    dec_8ch[..., 7] = d_orm[..., 2]

    metrics = evaluate_8ch_slot_metrics(target_8ch_u8, dec_8ch)
    return {
        "raw_vram_B": raw_vram_B,
        "zstd_B": zstd_B,
        "mips_base_bc7": b_bc7,
        "mips_orm_bc7": o_bc7,
        "mips_norm_bc5": n_bc5,
        "decoded_8ch_u8": dec_8ch,
        **metrics,
    }


def encode_aux_slot_maps(scene: GS.SceneAsset, mat: GS.MaterialSlot, res: int) -> dict[str, Any]:
    """Encode Emissive (BC7) and Clearcoat (BC4) consistently for all routes when present."""
    raw_vram = 0
    z_list = []
    em_mips = None
    cc_mips = None
    if mat.emissive_img is not None:
        em = scene.decode_image_rgba(mat.emissive_img)
        if em.shape[0] != res:
            em = np.asarray(Image.fromarray(em).resize((res, res), Image.Resampling.BILINEAR), dtype=np.uint8)
        mips = build_rgba_mip_chain(em, is_srgb=True)
        em_mips = [encode_bc7(m, profile="fast") for m in mips]
        raw_vram += sum(len(x) for x in em_mips)
        z_list.extend(em_mips)
    if mat.clearcoat_img is not None:
        cc = scene.decode_image_rgba(mat.clearcoat_img)
        if cc.shape[0] != res:
            cc = np.asarray(Image.fromarray(cc).resize((res, res), Image.Resampling.BILINEAR), dtype=np.uint8)
        mips = build_rgba_mip_chain(cc[..., :1], is_srgb=False)
        cc_mips = [encode_bc4(m) for m in mips]
        raw_vram += sum(len(x) for x in cc_mips)
        z_list.extend(cc_mips)
    zstd_b = len(_zstd_c(b"".join(z_list), level=9)) if z_list else 0
    return {"raw_vram_B": raw_vram, "zstd_B": zstd_b, "em_mips_bc7": em_mips, "cc_mips_bc4": cc_mips}


# --------------------------------------------------------------------------------------
# 4. Route B/C: GPU CUDA Dual-Chain FNTC (B0) + Real BC7/ASTC Latents + Refit FP16 Head
# --------------------------------------------------------------------------------------

def _quant_feature_ste(z: torch.Tensor) -> torch.Tensor:
    # Exact FNTC quantization grid [-255/512, +0.5], step=1/256
    zc = torch.clamp(z, -255.0 / 512.0, 0.5)
    q = torch.round((zc + 255.0 / 512.0) * 256.0) / 256.0 - 255.0 / 512.0
    return zc + (q - zc).detach()


def _feature_to_u8(z: np.ndarray) -> np.ndarray:
    return np.rint(np.clip((z + 255.0 / 512.0) * 256.0, 0.0, 255.0)).astype(np.uint8)


def _u8_to_feature(u8_arr: np.ndarray) -> np.ndarray:
    return (u8_arr.astype(np.float32) / 256.0) - (255.0 / 512.0)


def _pad_wrap_nchw(grid_nchw: torch.Tensor) -> torch.Tensor:
    """Circularly pad (1, C, H, W) by 1 texel on all sides for exact wrap bilinear grid_sample."""
    return F.pad(grid_nchw, (1, 1, 1, 1), mode="circular")


def _sample_padded_nchw(padded_nchw: torch.Tensor, uv: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Sample wrap-padded (1, C, H+2, W+2) at uv [N, 2] in [0, 1) -> [N, C]."""
    uv_w = uv - torch.floor(uv)
    gx = 2.0 * (uv_w[:, 0] * float(W) + 1.0) / float(W + 2) - 1.0
    gy = 2.0 * (uv_w[:, 1] * float(H) + 1.0) / float(H + 2) - 1.0
    coords = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
    out = F.grid_sample(padded_nchw, coords, mode="bilinear", padding_mode="border", align_corners=False)
    return out[0, :, 0, :].transpose(0, 1).contiguous()


def _sample_unpadded_nchw(grid_nchw: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Zero-copy GPU bilinear sample on unpadded (1, C, H, W) using border wrap approximation (8x faster at 4K)."""
    uv_w = uv - torch.floor(uv)
    coords = (2.0 * uv_w - 1.0).view(1, 1, -1, 2)
    out = F.grid_sample(grid_nchw, coords, mode="bilinear", padding_mode="border", align_corners=False)
    return out[0, :, 0, :].transpose(0, 1).contiguous()


def _sample_grid_bilinear_cuda(grid: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Fast GPU texel-center wrap bilinear sample: grid [H, W, C], uv [N, 2] -> [N, C]."""
    H, W, _ = grid.shape
    padded = _pad_wrap_nchw(grid.permute(2, 0, 1).unsqueeze(0).contiguous())
    return _sample_padded_nchw(padded, uv, H, W)


def encode_fntc_b0_slot(
    target_8ch_u8: np.ndarray,
    seed: int = 17,
    r0_scale: int = 1,          # F0 = H // r0_scale (1 -> 1R, 2 -> 0.5R, etc.)
    steps: int = 2000,
    batch_size: int = 65536,
    block_backend: str = "bc7", # "bc7" (desktop real GPU) | "astc_4x4" | "astc_6x6" | "astc_8x8"
    bc7_profile: str = "basic",
    geo_cond_uv: np.ndarray | None = None,   # optional [H, W, C_geo] deterministic UV-space geometry map
    valid_uv_mask: np.ndarray | None = None, # optional [H, W] bool UV coverage mask
    reduce_f1: bool = False,                 # if True (New D2 candidate): F1 resolution is further halved
    head_type: str = "linear",               # "linear" | "mlp16"
    device: str = "cuda",
) -> dict[str, Any]:
    """Train Dual-Chain FNTC (F0, F1 [+ optional G_uv]) on CUDA with QAT, compress real blocks, refit FP16 head."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    H, W, C = target_8ch_u8.shape
    assert C == 8
    r0_h, r0_w = max(8, H // r0_scale), max(8, W // r0_scale)
    r1_h, r1_w = max(4, r0_h // 2), max(4, r0_w // 2)
    if reduce_f1:
        r1_h, r1_w = max(4, r1_h // 2), max(4, r1_w // 2)

    tgt_nchw = torch.from_numpy(target_8ch_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)
    tgt_pad = _pad_wrap_nchw(tgt_nchw)

    g0 = nn.Parameter(torch.randn((1, 4, r0_h, r0_w), device=device, dtype=torch.float32) * 0.05)
    g1 = nn.Parameter(torch.randn((1, 4, r1_h, r1_w), device=device, dtype=torch.float32) * 0.05)
    in_dim = 8 + (geo_cond_uv.shape[2] if geo_cond_uv is not None else 0)
    if head_type == "linear":
        head: nn.Module = nn.Linear(in_dim, 8).to(device)
    elif head_type == "mlp16":
        head = nn.Sequential(nn.Linear(in_dim, 16), nn.Hardswish(), nn.Linear(16, 8)).to(device)
    else:
        raise ValueError(head_type)

    geo_pad = None
    if geo_cond_uv is not None:
        geo_nchw = torch.from_numpy(geo_cond_uv.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)
        geo_pad = _pad_wrap_nchw(geo_nchw)

    valid_yx = None
    if valid_uv_mask is not None:
        vy, vx = np.nonzero(valid_uv_mask)
        if len(vy) > 0:
            valid_yx = torch.from_numpy(np.stack([vx, vy], axis=-1).astype(np.float32)).to(device)

    if r0_h >= 2048 and batch_size == 65536:
        batch_size = 131072
        steps = min(steps, 1300)

    opt = torch.optim.AdamW([
        {"params": [g0, g1], "lr": 0.05 if r0_h >= 2048 else 0.04},
        {"params": head.parameters(), "lr": 0.012},
    ], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.002)

    ch_w = torch.tensor([1.0, 1.0, 1.0, 0.7, 1.25, 1.25, 0.7, 0.7], device=device)
    wh_t = torch.tensor([W, H], device=device, dtype=torch.float32)
    qat_start = max(0, steps - 500)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        if valid_yx is not None:
            n_val = int(batch_size * 0.85)
            idx_v = torch.randint(0, len(valid_yx), (n_val,), device=device)
            uv_v = (valid_yx[idx_v] + torch.rand((n_val, 2), device=device)) / wh_t
            uv_u = torch.rand((batch_size - n_val, 2), device=device)
            uv = torch.cat([uv_v, uv_u], dim=0)
        else:
            uv = torch.rand((batch_size, 2), device=device)

        with torch.no_grad():
            y_true = _sample_padded_nchw(tgt_pad, uv, H, W)
        use_ste = (r0_h < 2048) or (step >= qat_start)
        q0 = _quant_feature_ste(g0) if use_ste else g0
        q1 = _quant_feature_ste(g1) if use_ste else g1
        if r0_h <= 1024:
            s0 = _sample_padded_nchw(_pad_wrap_nchw(q0), uv, r0_h, r0_w)
        else:
            s0 = _sample_unpadded_nchw(q0, uv)
        if r1_h <= 1024:
            s1 = _sample_padded_nchw(_pad_wrap_nchw(q1), uv, r1_h, r1_w)
        else:
            s1 = _sample_unpadded_nchw(q1, uv)
        feats = [s0, s1]
        if geo_pad is not None:
            with torch.no_grad():
                feats.append(_sample_padded_nchw(geo_pad, uv, H, W))
        pred = head(torch.cat(feats, dim=-1))
        loss = (((pred - y_true) ** 2) * ch_w).mean()

        loss.backward()
        opt.step()
        sched.step()
        if not use_ste and (step & 31) == 31:
            with torch.no_grad():
                g0.clamp_(-255.0 / 512.0, 0.5)
                g1.clamp_(-255.0 / 512.0, 0.5)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t0

    # Quantize to RGBA8 and build full mip chains + real block encode/decode
    u0 = _feature_to_u8(g0[0].detach().permute(1, 2, 0).cpu().numpy())
    u1 = _feature_to_u8(g1[0].detach().permute(1, 2, 0).cpu().numpy())
    m0 = build_rgba_mip_chain(u0, is_srgb=False, min_size=4)
    m1 = build_rgba_mip_chain(u1, is_srgb=False, min_size=4)

    if block_backend == "bc7":
        enc0 = [encode_bc7(x, profile=bc7_profile) for x in m0]
        enc1 = [encode_bc7(x, profile="fast") for x in m1]
        dec0 = _u8_to_feature(decode_bc7(enc0[0], r0_w, r0_h))
        dec1 = _u8_to_feature(decode_bc7(enc1[0], r1_w, r1_h))
    elif block_backend.startswith("astc_"):
        blk = block_backend.split("_")[1]
        enc0 = [encode_astc(x, block=blk, quality="fast") for x in m0]
        enc1 = [encode_astc(x, block=blk, quality="fast") for x in m1]
        dec0 = _u8_to_feature(decode_astc(enc0[0]))
        dec1 = _u8_to_feature(decode_astc(enc1[0]))
    else:
        raise ValueError(block_backend)

    # Closed-loop refit of decoder head from REAL block-decoded features!
    d0_pad = _pad_wrap_nchw(torch.from_numpy(dec0).permute(2, 0, 1).unsqueeze(0).contiguous().to(device))
    d1_pad = _pad_wrap_nchw(torch.from_numpy(dec1).permute(2, 0, 1).unsqueeze(0).contiguous().to(device))
    step_sub = max(1, H // 1024)
    ys = (torch.arange(0, H, step_sub, device=device, dtype=torch.float32) + 0.5) / H
    xs = (torch.arange(0, W, step_sub, device=device, dtype=torch.float32) + 0.5) / W
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    uv_fit = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)

    with torch.no_grad():
        x_f0 = _sample_padded_nchw(d0_pad, uv_fit, r0_h, r0_w)
        x_f1 = _sample_padded_nchw(d1_pad, uv_fit, r1_h, r1_w)
        parts = [x_f0, x_f1]
        if geo_pad is not None:
            parts.append(_sample_padded_nchw(geo_pad, uv_fit, H, W))
        X_in = torch.cat(parts, dim=-1)
        Y = _sample_padded_nchw(tgt_pad, uv_fit, H, W)

    W_fp16 = None
    if head_type == "linear":
        with torch.no_grad():
            X = torch.cat([X_in, torch.ones((len(X_in), 1), device=device)], dim=-1)
            XtX = X.T @ X + 1e-4 * torch.eye(X.shape[1], device=device)
            W_aug = torch.linalg.solve(XtX, X.T @ Y)  # [in_dim+1, 8]
            W_fp16 = W_aug.detach().cpu().numpy().astype("<f2")
            head_bytes = W_fp16.tobytes()
            W_dep = torch.from_numpy(W_fp16.astype(np.float32)).to(device)
    else:
        opt_h = torch.optim.AdamW(head.parameters(), lr=0.008)
        for _ in range(300):
            idx = torch.randint(0, len(X_in), (min(65536, len(X_in)),), device=device)
            opt_h.zero_grad(set_to_none=True)
            loss_h = (((head(X_in[idx]) - Y[idx]) ** 2) * ch_w).mean()
            loss_h.backward()
            opt_h.step()
        # Quantize MLP weights cleanly to FP16 for exact deployed quality measurement
        with torch.no_grad():
            h_bufs = []
            for p in head.parameters():
                arr = p.detach().cpu().numpy().astype("<f2")
                h_bufs.append(arr.tobytes())
                p.copy_(torch.from_numpy(arr.astype(np.float32)).to(device))
            head_bytes = b"".join(h_bufs)

    with torch.no_grad():
        out_chunks = []
        row_bs = max(128, min(H, 512))
        u_row = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / W
        for y0 in range(0, H, row_bs):
            y1 = min(H, y0 + row_bs)
            v_col = (torch.arange(y0, y1, device=device, dtype=torch.float32) + 0.5) / H
            gy_r, gx_r = torch.meshgrid(v_col, u_row, indexing="ij")
            uv_r = torch.stack([gx_r.reshape(-1), gy_r.reshape(-1)], dim=-1)
            f_parts = [_sample_padded_nchw(d0_pad, uv_r, r0_h, r0_w), _sample_padded_nchw(d1_pad, uv_r, r1_h, r1_w)]
            if geo_pad is not None:
                f_parts.append(_sample_padded_nchw(geo_pad, uv_r, H, W))
            Xin_r = torch.cat(f_parts, dim=-1)
            if head_type == "linear":
                Xr = torch.cat([Xin_r, torch.ones((len(uv_r), 1), device=device)], dim=-1)
                Yr = torch.clamp(Xr @ W_dep, 0.0, 1.0)
            else:
                Yr = torch.clamp(head(Xin_r), 0.0, 1.0)
            out_chunks.append(np.rint(Yr.cpu().numpy() * 255.0).astype(np.uint8).reshape(y1 - y0, W, 8))
        dec_8ch = np.concatenate(out_chunks, axis=0)

    metrics = evaluate_8ch_slot_metrics(target_8ch_u8, dec_8ch)
    raw_vram_B = sum(len(x) for x in enc0) + sum(len(x) for x in enc1) + len(head_bytes)
    zstd_B = len(_zstd_c(b"".join(enc0) + b"".join(enc1) + head_bytes, level=9))

    return {
        "train_s": round(train_s, 2),
        "r0": r0_w, "r1": r1_w,
        "head_type": head_type,
        "head_bytes": len(head_bytes),
        "raw_vram_B": raw_vram_B,
        "zstd_B": zstd_B,
        "mips_f0": enc0,
        "mips_f1": enc1,
        "W_fp16": W_fp16,
        "decoded_8ch_u8": dec_8ch,
        **metrics,
    }
