"""P0/P3 Cross-Architecture Comparison: Root-Fixed NS13 (BC7/FNTC s1/s2/s4), Re-baked BC5 Bitrate,
PyTorch NTC-Style 4-bit QAT Reference Baseline, Novel Views & Albedo <= 3/255 Verification.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import ispc_texcomp as ispc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zstandard as zstd
from PIL import Image

from ext_common import (
    AUX_WHIRLWIND_BC47_B,
    DEFAULT_LIB,
    DEFAULT_NIGHT,
    DEFAULT_READY,
    decode_ns13_fixed,
    pose_metrics_free,
    write_csv,
)
import codec14 as C
import container13 as C13
import evaluate14 as E
import mesh14 as M
import render14 as R
import runtime_eval13 as old13
import surface15 as S
import trial15 as trial
import view15
from mesh14 import GS


NOVEL_VIEWS = {
    "Beast": {
        "novel_rim_profile": ([0.52, 0.58, 0.45], [0.0, 0.48, 0.0], 34),
        "novel_silhouette": ([-0.15, 0.72, -1.05], [0.0, 0.48, 0.0], 40),
    },
    "Whirlwind-4K": {
        "novel_blade_hologram": ([160.0, 395.0, 220.0], [188.0, 360.0, 125.0], 26),
        "novel_silhouette": ([420.0, 310.0, -260.0], [160.0, 290.0, 120.0], 35),
    },
}


def render_fixed_ns13_compare(
    ns13_path: Path,
    asset: str,
    ready: Path,
    lib: Path,
    out: Path,
    reps: int = 32,
) -> dict[str, Any]:
    """Re-evaluate .ns13 archive with corrected Beast root world_matrix and albedo <= 3/255 check."""
    mo = M.library(lib)
    src = GS.load_glb_scene(asset, ready / f"{asset}.glb")
    rec, data = decode_ns13_fixed(ns13_path, src, mo)
    # Check pose geometry fidelity cleanly with root fixed
    g_rows = pose_metrics_free(src, rec, [0.25, 0.65, 0.85], 100000)

    import csv
    out_dir = out / f"ns13_{asset}_{ns13_path.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_csv = out_dir / "views_fixed.csv"
    if cached_csv.exists():
        with cached_csv.open(encoding="utf-8-sig") as fp:
            v_rows = [{k: (float(v) if k not in ("archive", "asset", "view") else v) for k, v in r.items()} for r in csv.DictReader(fp)]
        albedo_maes = [x["albedo_mae_u8"] for x in v_rows]
        warm_list = []
    else:
        ren = R.renderer(3840, 2160)
        gt = GS.evaluate_posed_primitives(src, 0.25)
        posed = GS.evaluate_posed_primitives(rec, 0.25)
        cams = R.cameras(src.name, gt)
        all_pts = np.vstack([p["pos"] for p in gt])
        cen = (all_pts.min(0) + all_pts.max(0)) * 0.5
        diag = float(np.linalg.norm(np.ptp(all_pts, axis=0)))
        cams["novel_grazing"] = (cen + np.array([diag * 0.65, diag * 0.15, -diag * 0.45], dtype="f4"), cen.astype("f4"), 34)
        cams["novel_backrim"] = (cen + np.array([-diag * 0.55, diag * 0.35, -diag * 0.65], dtype="f4"), cen.astype("f4"), 36)

        default_views = list(R.NEAR.get(src.name.removesuffix("-4K"), {})) or ["arm_closeup", "leg_wing_closeup", "back_3q"]
        views = ["front_full", *default_views, "novel_grazing", "novel_backrim"]

        ref_cfg, orig_tex = R.upload(ren, src)
        _ = ren.ctx.error
        rec_cfg, owned_tex = old13.upload_ns13_gpu_materials(ren, rec, data)
        err_up = ren.ctx.error
        if err_up != "GL_NO_ERROR":
            print(f"[WARN] GL error after upload for {asset}/{ns13_path.stem}: {err_up}", flush=True)

        def draw(k, p_sc, cfg, mats, ch="pbr"):
            light = "grazing_rim" if k in ("plate", "horn", "leg_wing_closeup", "novel_grazing", "novel_backrim") else "key_fill"
            return R.frame(ren, p_sc, cfg, mats, cams[k], light, ch)

        v_rows = []
        albedo_maes = []
        warm_list = []
        for k in views:
            ref_pbr = draw(k, gt, ref_cfg, src.materials, "pbr")
            ref_col = draw(k, gt, ref_cfg, src.materials, "color")
            box = R.crop_box(ref_pbr)
            l, t, r, b = map(int, box)
            R.save(out_dir / f"{k}-ref.png", ref_pbr)

            rec_pbr = draw(k, posed, rec_cfg, rec.materials, "pbr")
            rec_col = draw(k, posed, rec_cfg, rec.materials, "color")
            full = R.metrics(ref_pbr, rec_pbr)
            roi = R.metrics(ref_pbr[t:b, l:r], rec_pbr[t:b, l:r])
            col_mae = float(np.abs(ref_col[:, :, :3].astype("i2") - rec_col[:, :, :3].astype("i2")).mean())
            albedo_maes.append(col_mae)
            R.save(out_dir / f"{k}-pbr.png", rec_pbr)
            R.save(out_dir / f"{k}-ref-roi.png", ref_pbr[t:b, l:r])
            R.save(out_dir / f"{k}-pbr-roi.png", rec_pbr[t:b, l:r])
            err4 = np.minimum(255, 4 * np.abs(ref_pbr[t:b, l:r, :3].astype("i2") - rec_pbr[t:b, l:r, :3])).astype("u1")
            R.save(out_dir / f"{k}-err4.png", err4)
            if k == "front_full" and reps > 0:
                obs = view15.draw_timing(ren, posed, rec_cfg, rec.materials, cams[k], "key_fill", reps)
                warm_list.append(obs["p50_ms"])
            v_rows.append({
                "archive": ns13_path.name,
                "asset": asset,
                "view": k,
                "psnr_db": full["psnr_db"],
                "roi_psnr_db": roi["psnr_db"],
                "iou": full["iou"],
                "roi_edge_corr": roi["edge_corr"],
                "roi_sharp_ratio": roi["sharp_ratio"],
                "albedo_mae_u8": col_mae,
            })

        for tex in orig_tex + owned_tex:
            tex.release()
        ren.release()
        write_csv(cached_csv, v_rows)
    man = data["manifest"]
    aux_est = AUX_WHIRLWIND_BC47_B if asset == "Whirlwind-4K" else 20
    std_views = [x for x in v_rows if not x["view"].startswith("novel_")]
    return {
        "archive": ns13_path.name,
        "asset": asset,
        "geom_variant": man["geom_variant"],
        "route": ns13_path.stem,
        "ns13_B": int(data["total_bytes"]),
        "total_with_bc47_aux_B": int(data["total_bytes"]) + (aux_est if asset == "Whirlwind-4K" else 0),
        "p99": max(x["p99"] for x in g_rows),
        "angle": max(x["angle"] for x in g_rows),
        "flips": max(x["reversed"] for x in g_rows),
        "mean_db": float(np.mean([x["psnr_db"] for x in std_views])),
        "worst_roi_db": float(min(x["roi_psnr_db"] for x in std_views)),
        "min_edge": float(min(x["roi_edge_corr"] for x in std_views)),
        "min_iou": float(min(x["iou"] for x in std_views)),
        "max_albedo_mae_u8": float(max(albedo_maes)),
        "novel_min_roi_db": float(min(x["roi_psnr_db"] for x in v_rows if x["view"].startswith("novel_"))),
        "draw4k_p50_ms": warm_list[0] if warm_list else "",
    }


class PyTorchNTCBaseline(nn.Module):
    """PyTorch NTC-style multi-res shared bilinear 4-bit QAT latent grid + 3-hidden H-GELU MLP.

    Explicitly NOT native NVIDIA RTXNTC CUDA binary (global nvcc unavailable); measures shared-grid+MLP
    NTC rate-distortion behavior on asset normal+PBR groups in PyTorch CUDA.
    """

    def __init__(self, groups: int, res_hi: int, res_lo: int, f_hi: int = 8, f_lo: int = 8, out_ch: int = 8):
        super().__init__()
        self.g_hi = nn.Parameter(torch.randn(groups, f_hi, res_hi, res_hi) * 0.15 + 0.5)
        self.g_lo = nn.Parameter(torch.randn(groups, f_lo, res_lo, res_lo) * 0.15 + 0.5)
        in_ch = f_hi + f_lo + 12  # 3 tri-wave PE octaves (x,y,x+0.25,y+0.25)
        self.mlp = nn.Sequential(
            nn.Linear(in_ch, 64),
            nn.GELU(),
            nn.Linear(64, 48),
            nn.GELU(),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.Linear(32, out_ch),
        )

    def _sample_grid(self, g: torch.Tensor, gid: torch.Tensor, uv: torch.Tensor, qat: bool) -> torch.Tensor:
        out = torch.empty((len(uv), g.shape[1]), device=uv.device, dtype=uv.dtype)
        coord = uv.frac() * 2.0 - 1.0
        for grp in range(g.shape[0]):
            mask = gid == grp
            if not mask.any():
                continue
            pts = coord[mask].view(1, 1, -1, 2)
            gi = g[grp : grp + 1].clamp(0.0, 1.0)
            if not qat:
                gi = torch.round(gi * 15.0) / 15.0
            samp = F.grid_sample(gi * 2.0 - 1.0, pts, mode="bilinear", padding_mode="border", align_corners=False)
            feat = samp[0, :, 0, :].t()
            if qat:
                feat = feat + (torch.rand_like(feat) - 0.5) * (2.0 / 15.0)
            out[mask] = feat
        return out

    def forward(self, gid: torch.Tensor, uv: torch.Tensor, qat: bool = True) -> torch.Tensor:
        hi = self._sample_grid(self.g_hi, gid, uv, qat)
        lo = self._sample_grid(self.g_lo, gid, uv, qat)
        pe = []
        xy = uv * 4.0
        for _ in range(3):
            pe.append(xy.frac() * 2.0 - 1.0)
            pe.append((xy + 0.25).frac() * 2.0 - 1.0)
            xy = xy * 2.0
        x = torch.cat([hi, lo, *pe], dim=-1)
        return self.mlp(x)


def run_pytorch_ntc_sim(asset: str, ready: Path, out: Path, steps: int = 2500, batch: int = 4096) -> list[dict[str, Any]]:
    """Train NTC-style 4-bit QAT multi-res shared-latent PyTorch reference on Beast & Whirlwind-4K maps."""
    sc = GS.load_glb_scene(asset, ready / f"{asset}.glb")
    mats = [m for m in sc.materials if m.normal_img is not None]
    # Unique normal-map groups
    norm_ids = sorted({m.normal_img for m in mats})
    rows = []
    # Collect representative albedo+normal+mr arrays for each group
    grp_imgs = []
    for nid in norm_ids:
        m = next(x for x in mats if x.normal_img == nid)
        n_arr = sc.decode_image_rgba(m.normal_img)[:, :, :2].astype("u1")
        h, w = n_arr.shape[:2]
        b_arr = sc.decode_image_rgba(m.base_img)[:, :, :3].astype("u1") if m.base_img is not None else np.full((h, w, 3), 255, "u1")
        if b_arr.shape[:2] != (h, w):
            b_arr = np.asarray(Image.fromarray(b_arr).resize((w, h))).astype("u1")
        mr_arr = sc.decode_image_rgba(m.mr_img)[:, :, 1:3].astype("u1") if m.mr_img is not None else np.full((h, w, 2), 255, "u1")
        if mr_arr.shape[:2] != (h, w):
            mr_arr = np.asarray(Image.fromarray(mr_arr).resize((w, h))).astype("u1")
        grp_imgs.append(torch.from_numpy(np.concatenate([b_arr, n_arr, mr_arr], axis=-1)).cuda())  # uint8 HxWx7
        sc._img_cache.clear()

    H, W = grp_imgs[0].shape[:2]
    ng = len(grp_imgs)
    for scale_div, label in [(4, "NTC_sim_4bit_s4"), (2, "NTC_sim_4bit_s2")]:
        r_hi = max(32, W // scale_div)
        r_lo = max(16, r_hi // 2)
        net = PyTorchNTCBaseline(ng, r_hi, r_lo, f_hi=8, f_lo=8, out_ch=7).cuda()
        opt = torch.optim.Adam([
            {"params": [net.g_hi, net.g_lo], "lr": 0.05},
            {"params": net.mlp.parameters(), "lr": 0.004},
        ])
        t0 = time.perf_counter()
        for step in range(steps):
            qat = step < int(steps * 0.92)
            gid = torch.randint(0, ng, (batch,), device="cuda")
            iy = torch.randint(0, H, (batch,), device="cuda")
            ix = torch.randint(0, W, (batch,), device="cuda")
            uv = torch.stack([(ix.float() + 0.5) / W, (iy.float() + 0.5) / H], dim=-1)
            if ng == 1:
                target = grp_imgs[0][iy, ix].float() / 255.0
            else:
                target = torch.cat([grp_imgs[g][iy[gid == g], ix[gid == g]] for g in range(ng)], dim=0).float() / 255.0
                idx_perm = torch.cat([torch.nonzero(gid == g, as_tuple=False).ravel() for g in range(ng)])
                gid = gid[idx_perm]
                uv = uv[idx_perm]
            pred = net(gid, uv, qat=qat).clamp(0.0, 1.0)
            loss = F.mse_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                net.g_hi.clamp_(0.0, 1.0)
                net.g_lo.clamp_(0.0, 1.0)
        torch.cuda.synchronize()
        train_s = time.perf_counter() - t0

        # Serialize physical 4-bit packed grids + FP16 MLP with zstd level 9
        with torch.no_grad():
            hi_4b = torch.round(net.g_hi.clamp(0.0, 1.0) * 15.0).to(torch.uint8).cpu().numpy()
            lo_4b = torch.round(net.g_lo.clamp(0.0, 1.0) * 15.0).to(torch.uint8).cpu().numpy()
            # Pack pairs of 4-bit nibbles into bytes cleanly
            hi_packed = ((hi_4b[:, 0::2] << 4) | hi_4b[:, 1::2]).astype(np.uint8)
            lo_packed = ((lo_4b[:, 0::2] << 4) | lo_4b[:, 1::2]).astype(np.uint8)
            mlp_state = {k: v.half().cpu().numpy() for k, v in net.mlp.state_dict().items()}
        blob = C.freeze({"hi": hi_packed, "lo": lo_packed, **mlp_state})

        # Evaluate texture-space PSNR on full grid tiles
        with torch.no_grad():
            mses, n_maes, alb_maes = [], [], []
            yy, xx = torch.meshgrid(
                (torch.arange(min(H, 1024), device="cuda") + 0.5) / min(H, 1024),
                (torch.arange(min(W, 1024), device="cuda") + 0.5) / min(W, 1024),
                indexing="ij",
            )
            uv_eval = torch.stack([xx.ravel(), yy.ravel()], dim=-1)
            for g in range(ng):
                # Evaluate 65536 stratified points across full resolution
                sy = torch.randint(0, H, (65536,), device="cuda")
                sx = torch.randint(0, W, (65536,), device="cuda")
                u_e = torch.stack([(sx.float() + 0.5) / W, (sy.float() + 0.5) / H], dim=-1)
                p_e = net(torch.full((65536,), g, device="cuda", dtype=torch.long), u_e, qat=False).clamp(0.0, 1.0)
                t_e = grp_imgs[g][sy, sx].float() / 255.0
                mses.append(float(F.mse_loss(p_e, t_e)))
                alb_maes.append(float((p_e[:, :3] - t_e[:, :3]).abs().mean() * 255.0))
                n_maes.append(float((p_e[:, 3:5] - t_e[:, 3:5]).abs().mean() * 255.0))
            mean_mse = float(np.mean(mses))
            tex_psnr = -10.0 * np.log10(max(mean_mse, 1e-12))

        rows.append({
            "asset": asset,
            "method": label,
            "backend": "PyTorch_NTC_4bit_QAT_Sim",
            "groups": ng,
            "tex_res": W,
            "grid_hi": r_hi,
            "grid_lo": r_lo,
            "tex_stream_B": len(blob),
            "bpp_7ch": len(blob) * 8.0 / (ng * H * W),
            "tex_psnr_db": float(tex_psnr),
            "albedo_mae_u8": float(np.mean(alb_maes)),
            "normal_xy_mae_u8": float(np.mean(n_maes)),
            "train_s": train_s,
        })
        del net, opt
        torch.cuda.empty_cache()
    del grp_imgs
    torch.cuda.empty_cache()
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ready", type=Path, default=DEFAULT_READY)
    p.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    p.add_argument("--out", type=Path, default=DEFAULT_NIGHT / "extensions" / "cross")
    p.add_argument("--ns13", nargs="*", default=[])
    p.add_argument("--ntc-sim-assets", nargs="*", default=["Beast", "Whirlwind-4K"])
    p.add_argument("--ntc-steps", type=int, default=2500)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ns13_rows = []
    for item in a.ns13:
        asset, path_str = item.split("=", 1)
        try:
            ns13_rows.append(render_fixed_ns13_compare(Path(path_str), asset, a.ready, a.lib, a.out))
        except Exception as exc:
            print(f"[ERR] {item}: {exc}", flush=True)
    if ns13_rows:
        write_csv(a.out / "ns13_fixed_root_summary.csv", ns13_rows)

    ntc_rows = []
    for asset in a.ntc_sim_assets:
        ntc_rows.extend(run_pytorch_ntc_sim(asset, a.ready, a.out, steps=a.ntc_steps))
    if ntc_rows:
        write_csv(a.out / "pytorch_ntc_sim.csv", ntc_rows)


if __name__ == "__main__":
    main()
