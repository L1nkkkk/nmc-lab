"""Base carrier simplification ratio sweep across planar (flat, disp8, sep) and curved
PN-Triangle (pn_flat, pn_disp8, pn_sep) methods on Beast and Whirlwind-4K.
Measures exact carrier viability, serialized bytes, bidirectional surface P99, and normal errors.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import igl
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec14
import evaluate14
import mesh14
import pn14
import train14
import explore14


def eval_geometry_variants(glb_path: Path, mo_path: Path, ratios: list[float], permissive: bool,
                           steps: int, batch: int, seed: int, samples: int, out_csv: Path,
                           coarse: int = 128, width: int = 48):
    device = torch.device("cuda")
    mo = mesh14.MeshOpt(mo_path)
    sc_ref = mesh14.GS.load_glb_scene(glb_path.stem, glb_path)
    ref_parts = mesh14.parts(sc_ref)
    v_ref_bind = np.vstack([x.pos for x in ref_parts]).astype("f8")
    f_ref_list, off = [], 0
    for x in ref_parts:
        f_ref_list.append(x.faces + off)
        off += len(x.pos)
    f_ref_bind = np.vstack(f_ref_list).astype("i4")

    poses = [0.25, 0.65] if glb_path.stem != "Whirlwind-4K" else [0.25, 0.65, 0.85]
    posed_refs = {t: mesh14.GS.evaluate_posed_primitives(sc_ref, t) for t in poses}
    scale = max(float(np.linalg.norm(np.ptp(np.vstack([x["pos"] for x in posed_refs[0.25]]), axis=0))), 1e-8)

    groups, mapping = train14.pbr_groups(sc_ref, 256)
    s_meta, rig_aux = codec14.scene_info(sc_ref, mapping)
    ref_faces_total = sum(len(x.faces) for x in ref_parts)

    rows = []
    for ratio in ratios:
        torch.manual_seed(seed)
        np.random.seed(seed)
        try:
            base_dict = mesh14.encode_base(sc_ref, mo, ratio, permissive)
            base_parts = mesh14.decode_base(base_dict, mo)
        except Exception as e:
            rows.append({"asset": glb_path.stem, "ratio_target": ratio, "permissive": permissive, "mode": "FAIL_SIMPLIFY", "error": str(e)})
            continue

        carrier_faces = sum(len(x.faces) for x in base_parts)
        ratio_actual = carrier_faces / max(ref_faces_total, 1)
        import zstandard as zstd
        base_zstd_B = len(zstd.ZstdCompressor(level=9).compress(explore14.pack_np_dict(base_dict)))

        # Precompute planar and PN refined carriers + exact targets
        _, c_flat = mesh14.carrier(base_parts, mapping, 2)
        _, c_pn = pn14.pn_carrier(base_parts, mapping, 2)
        _, _, cp_f = igl.point_mesh_squared_distance(c_flat["pos"].astype("f8"), v_ref_bind, f_ref_bind)
        tgt_f = (cp_f - c_flat["pos"]).astype(np.float32)
        _, _, cp_pn = igl.point_mesh_squared_distance(c_pn["pos"].astype("f8"), v_ref_bind, f_ref_bind)
        tgt_pn = (cp_pn - c_pn["pos"]).astype(np.float32)

        def eval_and_log(mode_name: str, delta: np.ndarray | None, use_pn: bool, extra_bytes: int, train_s: float):
            prims, stats = pn14.build_refined_with_disp(base_parts, delta, 2, use_pn=use_pn)
            sc_dec = codec14.restore_scene(s_meta, prims,
                                          explore14.unpack_np_dict(zstd_dec(rig_aux["rig"])) if rig_aux.get("rig") else {},
                                          {})
            r2c_worst, c2r_worst, ang_worst = 0.0, 0.0, 0.0
            for pose in poses:
                pr = mesh14.GS.evaluate_posed_primitives(sc_dec, pose)
                va, fa = evaluate14.triangles(posed_refs[pose])
                vb, fb = evaluate14.triangles(pr)
                m1 = evaluate14.directional((va, fa), (vb, fb), samples, scale, seed)
                m2 = evaluate14.directional((vb, fb), (va, fa), samples, scale, seed)
                r2c_worst = max(r2c_worst, m1["p99_ppm"])
                c2r_worst = max(c2r_worst, m2["p99_ppm"])
                ang_worst = max(ang_worst, m1["angle_mean"], m2["angle_mean"])
            worst = max(r2c_worst, c2r_worst)
            rows.append({
                "asset": glb_path.stem, "ratio_target": ratio, "ratio_actual": round(ratio_actual, 4),
                "permissive": permissive, "carrier_faces": carrier_faces, "mode": mode_name,
                "base_zstd_B": base_zstd_B, "geo_extra_B": extra_bytes, "worst_p99_ppm": round(worst, 2),
                "r2c_p99_ppm": round(r2c_worst, 2), "c2r_p99_ppm": round(c2r_worst, 2),
                "worst_angle_deg": round(ang_worst, 3), "damped": stats["damped"],
                "raw_reversed": stats["raw_object_reversed"], "train_s": round(train_s, 2),
            })
            print(f"  [{glb_path.stem} r={ratio:.4f} ({ratio_actual:.4f}) | {mode_name:8s}] base={base_zstd_B:,} B | worst_p99={worst:8.1f} ppm | ang={ang_worst:5.2f} deg | rev={stats['raw_object_reversed']}")

        # 1. Analytical zero-byte predictors: flat, pn_flat
        eval_and_log("flat", None, False, 0, 0.0)
        eval_and_log("pn_flat", None, True, 0, 0.0)

        # 2. Quantized oracle 8-bit: disp8, pn_disp8
        for mname, cdata, td, is_pn in [("disp8", c_flat, tgt_f, False), ("pn_disp8", c_pn, tgt_pn, True)]:
            rad = np.maximum(cdata["radius"], 1e-8)
            q_d = np.rint(np.clip(td / rad, -1.0, 1.0) * 127.0).clip(-127, 127).astype(np.int8)
            import zstandard as zstd
            c_bytes = len(zstd.ZstdCompressor(level=9).compress(q_d.tobytes()))
            rec_d = (q_d.astype(np.float32) / 127.0) * cdata["radius"]
            eval_and_log(mname, rec_d, is_pn, c_bytes, 0.0)

        # 3. Neural geo-only displacement: sep, pn_sep
        for mname, cdata, td, is_pn in [("sep", c_flat, tgt_f, False), ("pn_sep", c_pn, tgt_pn, True)]:
            net = explore14.ExploreSurface("sep", len(groups), coarse, 64, width).to(device)
            feat_t = torch.from_numpy(cdata["feat"]).to(device)
            uv_v = torch.from_numpy(cdata["uv"]).to(device)
            grp_v = torch.from_numpy(cdata["group"]).to(device)
            rad_t = torch.clamp(torch.from_numpy(cdata["radius"]).to(device), min=1e-6)
            tgt_t = torch.from_numpy(td).to(device)
            valid_idx = torch.nonzero(torch.from_numpy(cdata["radius"]).squeeze(-1) > 0).to(device).squeeze(-1)
            opt = torch.optim.Adam(
                [{"params": [net.geo_low], "lr": 1.2e-2}, {"params": list(net.geo.parameters()), "lr": 4e-3}]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
            t0 = time.perf_counter()
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                sel = valid_idx[torch.randint(0, len(valid_idx), (min(batch, len(valid_idx)),), device=device)]
                pred = net.displacement(uv_v[sel], grp_v[sel], feat_t[sel])
                loss = torch.nn.functional.l1_loss(pred / rad_t[sel], tgt_t[sel] / rad_t[sel])
                loss.backward()
                opt.step()
                sched.step()
            ts = time.perf_counter() - t0
            net.eval()
            with torch.no_grad():
                delta = np.vstack([
                    net.displacement(uv_v[s:s+65536], grp_v[s:s+65536], feat_t[s:s+65536]).cpu().numpy()
                    for s in range(0, len(uv_v), 65536)
                ])
            import zstandard as zstd
            geo_blob = zstd.ZstdCompressor(level=9).compress(
                explore14.quantize_tensor(net.geo_low)["raw"] + b"".join(explore14.quantize_tensor(p)["raw"] for p in net.geo.parameters())
            )
            eval_and_log(mname, delta, is_pn, len(geo_blob), ts)

        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)


def zstd_dec(b: bytes) -> bytes:
    import zstandard as zstd
    return zstd.ZstdDecompressor().decompress(b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--glb", required=True)
    p.add_argument("--lib", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ratios", type=float, nargs="+", default=[0.05, 0.0625, 0.10, 0.125, 0.25])
    p.add_argument("--permissive", action="store_true")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--samples", type=int, default=80000)
    p.add_argument("--coarse", type=int, default=128)
    p.add_argument("--width", type=int, default=48)
    args = p.parse_args()
    eval_geometry_variants(
        Path(args.glb), Path(args.lib), args.ratios, args.permissive,
        args.steps, args.batch, args.seed, args.samples, Path(args.out),
        coarse=args.coarse, width=args.width,
    )


if __name__ == "__main__":
    main()
