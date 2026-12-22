"""Cross-asset frozen-decoder transfer experiment:
Loads frozen `geo` and `mat` MLP weights trained on source asset (e.g. Beast),
and optimizes ONLY target asset feature grids (`low`, `geo_low`, `detail`) with MLP frozen.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec14
import evaluate14
import gate14
import mesh14
import network14
import render14
import train14
import explore14


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-n14", required=True, help="Trained source .n14 (e.g. Beast sep.n14) supplying frozen MLPs")
    p.add_argument("--target-glb", required=True, help="Target held-out GLB (e.g. FireDragon.glb)")
    p.add_argument("--out", required=True)
    p.add_argument("--lib", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ratio", type=float, default=0.0625)
    p.add_argument("--res", type=int, default=1024)
    p.add_argument("--coarse", type=int, default=128)
    p.add_argument("--fine", type=int, default=512)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gallery").mkdir(exist_ok=True)

    device = torch.device(args.device)
    mo = mesh14.MeshOpt(Path(args.lib))
    src_meta, src_chunks = codec14.unpack(Path(args.source_n14))
    src_net = network14.Surface.restore(src_meta["net"], src_chunks["net"], device)
    src_state = src_net.state_dict()
    src_width = int(src_meta["net"]["width"])

    in_path = Path(args.target_glb)
    sc_ref = mesh14.GS.load_glb_scene(in_path.stem, in_path)
    groups, mapping = train14.pbr_groups(sc_ref, args.res)
    tex = train14.targets(sc_ref, groups, args.res, device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Feature-only transfer model: initialize grids fresh, copy & freeze MLPs from source
    net = explore14.ExploreSurface("sep", len(groups), args.coarse, args.fine, src_width).to(device)
    with torch.no_grad():
        for k, v in src_state.items():
            if (k.startswith("mat.") or k.startswith("geo.")) and k in net.state_dict():
                net.state_dict()[k].copy_(v.to(device))
    for n, param in net.named_parameters():
        if n.startswith("mat.") or n.startswith("geo."):
            param.requires_grad_(False)

    base_dict = mesh14.encode_base(sc_ref, mo, args.ratio, False)
    base_parts = mesh14.decode_base(base_dict, mo)
    _, cdata = mesh14.carrier(base_parts, mapping, 2)

    ref_parts = mesh14.parts(sc_ref)
    v_ref_bind = np.vstack([x.pos for x in ref_parts]).astype("f8")
    f_ref_list, off = [], 0
    for x in ref_parts:
        f_ref_list.append(x.faces + off)
        off += len(x.pos)
    f_ref_bind = np.vstack(f_ref_list).astype("i4")
    import igl
    _, _, cp = igl.point_mesh_squared_distance(cdata["pos"].astype("f8"), v_ref_bind, f_ref_bind)
    tgt_delta = (cp - cdata["pos"]).astype(np.float32)

    train_s, peak_b, log_last = explore14.train_explore(net, cdata, tgt_delta, tex, args.steps, args.batch, device)

    s_meta, rig_aux = codec14.scene_info(sc_ref, mapping)
    meta = {
        "mode": "sep",
        "variant": "transfer_feat_only",
        "groups": len(groups),
        "coarse": args.coarse,
        "fine": args.fine,
        "width": src_width,
        "res": args.res,
        "mapping": mapping,
        "use_pn": False,
        "radius_scale": 0.32,
        "scene_info": s_meta,
    }
    arch = out / "transfer_feat_only.e14"
    sizes = explore14.pack_e14(
        arch, meta,
        {
            "base": explore14.pack_np_dict(base_dict),
            "net": explore14.freeze_net(net),
            "disp": b"", "patch": b"",
            "rig": rig_aux.get("rig", b""),
            "aux": rig_aux.get("aux", b""),
        },
    )

    sc_dec, maps_dec, _, stats_dec, geo_ms, bake_ms, ph, mh = explore14.decode_e14_archive(arch, mo, args.device, level=2, textures=True)
    poses = [0.25, 0.65, 0.85]
    posed_refs = {pose: mesh14.GS.evaluate_posed_primitives(sc_ref, pose) for pose in poses}
    scale = max(float(np.linalg.norm(np.ptp(np.vstack([x["pos"] for x in posed_refs[0.25]]), axis=0))), 1e-8)

    surf_rows = []
    worst_p99 = 0.0
    for pose in poses:
        posed_rec = mesh14.GS.evaluate_posed_primitives(sc_dec, pose)
        va, fa = evaluate14.triangles(posed_refs[pose])
        vb, fb = evaluate14.triangles(posed_rec)
        m1 = evaluate14.directional((va, fa), (vb, fb), 100000, scale, args.seed)
        m2 = evaluate14.directional((vb, fb), (va, fa), 100000, scale, args.seed)
        worst_p99 = max(worst_p99, m1["p99_ppm"], m2["p99_ppm"])
        surf_rows.append({
            "mode": "transfer_feat_only", "pose": pose, "stream_bytes": sizes["bytes"],
            "ref_to_rec_p99_ppm": m1["p99_ppm"], "ref_to_rec_angle_mean": m1["angle_mean"],
            "rec_to_ref_p99_ppm": m2["p99_ppm"], "rec_to_ref_angle_mean": m2["angle_mean"],
        })

    # Render pose 0.25 PBR ROI comparison
    ren = render14.renderer(1920, 1080)
    posed0 = posed_refs[0.25]
    cams = render14.cameras(in_path.stem, posed0)
    cfg_ref, _tr = render14.upload(ren, sc_ref)
    cfg_dec, _td = render14.upload(ren, sc_dec, maps=maps_dec, mapping=mapping, aux=None)
    posed_dec0 = mesh14.GS.evaluate_posed_primitives(sc_dec, 0.25)
    view_rows = []
    min_pbr = 999.0
    for vname in list(cams.keys())[:4]:
        ref_img = render14.frame(ren, posed0, cfg_ref, sc_ref.materials, cams[vname], "key_fill", "pbr")
        rec_img = render14.frame(ren, posed_dec0, cfg_dec, sc_dec.materials, cams[vname], "key_fill", "pbr")
        x0, y0, x1, y1 = render14.crop_box(ref_img)
        m_full = render14.metrics(ref_img, rec_img)
        m_roi = render14.metrics(ref_img[y0:y1, x0:x1], rec_img[y0:y1, x0:x1])
        min_pbr = min(min_pbr, m_roi["psnr_db"])
        view_rows.append({"view": vname, "psnr_db": m_full["psnr_db"], "roi_psnr_db": m_roi["psnr_db"], "roi_edge_corr": m_roi["edge_corr"]})

    pd.DataFrame(surf_rows).to_csv(out / "surface.csv", index=False)
    pd.DataFrame(view_rows).to_csv(out / "views.csv", index=False)
    pd.DataFrame([{**sizes, "train_seconds": round(train_s, 3), "worst_p99_ppm": worst_p99, "min_pbr_roi_db": min_pbr}]).to_csv(out / "summary.csv", index=False)
    print(f"Transfer summary: bytes={sizes['bytes']:,} | worst_p99={worst_p99:.1f} ppm | min_pbr_roi={min_pbr:.2f} dB")


if __name__ == "__main__":
    main()
