"""Stage 1 Pilot: Filter Route A (BC7+BC5 / ASTC) vs Route B (CUDA FNTC B0 + BC7 / ASTC) on Arms, Head, Wings_1."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/nsc13"))
import glb_scene as GS
import tex_codecs as TC


def main():
    run_dir = REPO / "runs/nsc13-20261222T041000Z"
    sc = GS.load_glb_scene("Whirlwind-4K", REPO / "data/nsc13/ready/Whirlwind-4K.glb")
    slots = [(7, "M_Robot_Arms"), (1, "M_Robot_Head"), (5, "M_Robot_Wings_1")]
    rows = []

    for sid, sname in slots:
        master = sc.build_slot_8ch_u8(sid)
        for res in (1024, 4096):
            tgt = GS.downsample_8ch_target(master, res)
            ra = TC.encode_route_a_slot(tgt, "fast")
            rows.append({
                "slot_id": sid, "slot": sname, "res": res, "method": "RouteA_BC7_BC5",
                "backend": "bc7+bc5", "r0": res, "r1": res, "train_s": 0.0,
                "raw_vram_B": ra["raw_vram_B"], "zstd_B": ra["zstd_B"],
                "psnr_8ch_db": ra["psnr_8ch_db"], "psnr_rgb_db": ra["psnr_rgb_db"],
                "psnr_orm_db": ra["psnr_orm_db"], "norm_p95_deg": ra["norm_p95_deg"],
            })
            print(f"[{sname:13s} {res:4d}] RouteA BC7+BC5  | vram={ra['raw_vram_B']:9,d} zstd={ra['zstd_B']:9,d} | 8ch={ra['psnr_8ch_db']:.2f}dB n95={ra['norm_p95_deg']:.2f}°", flush=True)

            # FNTC-B0 Dual-Chain with real BC7 latents (r0_scale=1 -> 1R+0.5R; r0_scale=2 -> 0.5R+0.25R)
            for rscale, label in ((1, "FNTC_B0_1R_BC7"), (2, "FNTC_B0_0.5R_BC7")):
                prof = "basic" if res <= 1024 else "fast"
                rb = TC.encode_fntc_b0_slot(tgt, seed=17, r0_scale=rscale, steps=2000, block_backend="bc7", bc7_profile=prof)
                rows.append({
                    "slot_id": sid, "slot": sname, "res": res, "method": label,
                    "backend": "bc7", "r0": rb["r0"], "r1": rb["r1"], "train_s": rb["train_s"],
                    "raw_vram_B": rb["raw_vram_B"], "zstd_B": rb["zstd_B"],
                    "psnr_8ch_db": rb["psnr_8ch_db"], "psnr_rgb_db": rb["psnr_rgb_db"],
                    "psnr_orm_db": rb["psnr_orm_db"], "norm_p95_deg": rb["norm_p95_deg"],
                })
                print(f"[{sname:13s} {res:4d}] {label:16s} | train={rb['train_s']:4.1f}s vram={rb['raw_vram_B']:9,d} zstd={rb['zstd_B']:9,d} | 8ch={rb['psnr_8ch_db']:.2f}dB n95={rb['norm_p95_deg']:.2f}°", flush=True)

            # Mobile ASTC reference on 1024^2 (4x4, 6x6, 8x8) and 4096^2 Arms (6x6)
            if res == 1024 or (sid == 7 and res == 4096):
                blks = ("4x4", "6x6", "8x8") if res == 1024 else ("6x6",)
                for blk in blks:
                    r_astc = TC.encode_fntc_b0_slot(tgt, seed=17, r0_scale=1, steps=2000, block_backend=f"astc_{blk}")
                    rows.append({
                        "slot_id": sid, "slot": sname, "res": res, "method": f"FNTC_B0_1R_ASTC_{blk}",
                        "backend": f"astc_{blk}", "r0": r_astc["r0"], "r1": r_astc["r1"], "train_s": r_astc["train_s"],
                        "raw_vram_B": r_astc["raw_vram_B"], "zstd_B": r_astc["zstd_B"],
                        "psnr_8ch_db": r_astc["psnr_8ch_db"], "psnr_rgb_db": r_astc["psnr_rgb_db"],
                        "psnr_orm_db": r_astc["psnr_orm_db"], "norm_p95_deg": r_astc["norm_p95_deg"],
                    })
                    print(f"[{sname:13s} {res:4d}] FNTC_ASTC_{blk:6s} | vram={r_astc['raw_vram_B']:9,d} zstd={r_astc['zstd_B']:9,d} | 8ch={r_astc['psnr_8ch_db']:.2f}dB n95={r_astc['norm_p95_deg']:.2f}°", flush=True)

    m_dir = run_dir / "metrics"
    with (m_dir / "slot_pilot.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
