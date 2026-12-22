"""End-to-end CPU/GPU stage latency breakdown for NSC 14 archives:
io_unpack_ms, base_subdiv_ms, cuda_geo_disp_ms, guard_deform_ms,
pytorch_bake_ms, gl_upload_ms, lbs_pose_ms, render_3840x2160_pbr_ms.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec14
import mesh14
import network14
import render14


def profile_archive(arch_path: Path, glb_path: Path, mo_path: Path, level: int = 2, view_name: str | None = None):
    mo = mesh14.MeshOpt(mo_path)
    device = torch.device("cuda")

    # Warm CUDA runtime once
    torch.zeros(1, device=device)
    torch.cuda.synchronize()

    # 1) Disk read + zstd unpack
    t0 = time.perf_counter()
    meta, raw = codec14.unpack(arch_path)
    t1 = time.perf_counter()
    io_unpack_ms = (t1 - t0) * 1000.0
    if meta["net"]["mode"] == "full":
        level = 0

    # 2) Base decode + subdivision carrier build
    t2 = time.perf_counter()
    base = mesh14.decode_base(raw["base"], mo)
    refined, x = mesh14.carrier(base, meta["mapping"], level)
    t3 = time.perf_counter()
    base_subdiv_ms = (t3 - t2) * 1000.0

    # 3) Model restore + CUDA neural geometry displacement
    torch.cuda.synchronize()
    t4 = time.perf_counter()
    net = network14.Surface.restore(meta["net"], raw["net"], "cuda")
    pos = x["pos"].copy()
    if level and meta["net"]["mode"] not in network14.CONTROLS:
        ids = np.flatnonzero(x["radius"][:, 0] > 0)
        for start in range(0, len(ids), 65536):
            k = ids[start : start + 65536]
            inp = [torch.as_tensor(x[key][k], device="cuda") for key in ("uv", "group", "feat")]
            with torch.inference_mode():
                pos[k] += x["radius"][k] * net.displacement(*inp).cpu().numpy()
    torch.cuda.synchronize()
    t5 = time.perf_counter()
    cuda_geo_disp_ms = (t5 - t4) * 1000.0

    # 4) Displacement guard + deform + scene restore
    t6 = time.perf_counter()
    if level and meta["net"]["mode"] not in network14.CONTROLS:
        pos, raw_rev, damped = mesh14.limit_motion(x["pos"], pos, x["faces"])
    else:
        raw_rev, damped = 0, 0
    prims = mesh14.deform(refined, pos)
    sc = codec14.restore_scene(meta, prims, raw["rig"], raw["aux"])
    t7 = time.perf_counter()
    guard_deform_ms = (t7 - t6) * 1000.0

    # 5) PyTorch CUDA PBR bake
    torch.cuda.synchronize()
    t8 = time.perf_counter()
    maps = {}
    with torch.inference_mode():
        for i in range(meta["net"]["groups"]):
            maps[i] = network14.bake(net, i, meta["resolution"], "cuda")
    torch.cuda.synchronize()
    t9 = time.perf_counter()
    pytorch_bake_ms = (t9 - t8) * 1000.0

    # 6) OpenGL context + upload + LBS skinning + 4K PBR frame
    ren = render14.renderer(3840, 2160)
    t10 = time.perf_counter()
    cfg, _tex = render14.upload(ren, sc, maps=maps, mapping=meta["mapping"], aux=raw["aux"])
    ren.ctx.finish()
    t11 = time.perf_counter()
    gl_upload_ms = (t11 - t10) * 1000.0

    # LBS pose eval (median over 20 frames)
    lbs_times = []
    for pval in np.linspace(0.0, 1.0, 20, endpoint=False):
        tp0 = time.perf_counter()
        posed = mesh14.GS.evaluate_posed_primitives(sc, float(pval))
        tp1 = time.perf_counter()
        lbs_times.append((tp1 - tp0) * 1000.0)
    lbs_pose_p50_ms = float(np.median(lbs_times))

    # Render frame (warmup + median over 10 frames @ 3840x2160)
    posed0 = mesh14.GS.evaluate_posed_primitives(sc, 0.25)
    cams = render14.cameras(glb_path.stem, posed0)
    vname = view_name or next(iter(cams.keys()))
    cam = cams[vname]
    for _ in range(3):
        _ = render14.frame(ren, posed0, cfg, sc.materials, cam, "key_fill", "pbr")
    ren.ctx.finish()
    r_times = []
    for _ in range(10):
        tr0 = time.perf_counter()
        _ = render14.frame(ren, posed0, cfg, sc.materials, cam, "key_fill", "pbr")
        ren.ctx.finish()
        tr1 = time.perf_counter()
        r_times.append((tr1 - tr0) * 1000.0)
    render_4k_pbr_p50_ms = float(np.median(r_times))

    return {
        "asset": glb_path.stem,
        "archive": arch_path.name,
        "res": int(meta["resolution"]),
        "groups": int(meta["net"]["groups"]),
        "vertices_l2": len(pos),
        "faces_l2": len(x["faces"]),
        "io_unpack_ms": round(io_unpack_ms, 2),
        "base_subdiv_ms": round(base_subdiv_ms, 2),
        "cuda_geo_disp_ms": round(cuda_geo_disp_ms, 2),
        "guard_deform_ms": round(guard_deform_ms, 2),
        "pytorch_bake_ms": round(pytorch_bake_ms, 2),
        "gl_upload_ms": round(gl_upload_ms, 2),
        "lbs_pose_p50_ms": round(lbs_pose_p50_ms, 2),
        "render_4k_pbr_p50_ms": round(render_4k_pbr_p50_ms, 2),
        "cold_load_total_ms": round(io_unpack_ms + base_subdiv_ms + cuda_geo_disp_ms + guard_deform_ms + pytorch_bake_ms + gl_upload_ms, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lib", required=True)
    p.add_argument("--ready", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--items", nargs="+", required=True, help="Pairs of AssetName=archive_path")
    args = p.parse_args()

    rows = []
    for item in args.items:
        asset, arch = item.split("=", 1)
        r = profile_archive(Path(arch), Path(args.ready) / f"{asset}.glb", Path(args.lib))
        print(r)
        rows.append(r)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
