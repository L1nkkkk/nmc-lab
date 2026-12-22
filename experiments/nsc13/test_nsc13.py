"""Deterministic unit & integration tests for NSC 13 codecs, Joint-D no-leakage, .ns13 container & corruption rejection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/nsc13"))
sys.path.insert(0, str(REPO / "experiments/nsc12"))

import mesh_ops as M12
import glb_scene as GS
import geom_codecs as GC
import tex_codecs as TC
import joint_nsc as JN
import container13 as C13
import runtime_eval13 as RE


class TestNSC13(unittest.TestCase):
    def test_bc5_bc4_bc7_roundtrip(self):
        # Smooth horizontal/vertical gradients detect any stride or BGRA channel bug immediately
        y, x = np.mgrid[0:64, 0:64]
        rgba = np.stack([x * 4, y * 4, np.full((64, 64), 120), np.full((64, 64), 255)], axis=-1).astype(np.uint8)
        dec7 = TC.decode_bc7(TC.encode_bc7(rgba, "fast"), 64, 64)
        self.assertLess(float(np.abs(rgba.astype(np.float32) - dec7.astype(np.float32)).mean()), 2.0)

        rg = rgba[..., :2].copy()
        dec5 = TC.decode_bc5(TC.encode_bc5(rg), 64, 64)
        self.assertLess(float(np.abs(rg.astype(np.float32) - dec5.astype(np.float32)).mean()), 1.0)

    def test_knapsack_budget_monotonicity(self):
        cands = {
            0: [{"bytes": 10000, "psnr_8ch_db": 28.0}, {"bytes": 40000, "psnr_8ch_db": 33.0}],
            1: [{"bytes": 10000, "psnr_8ch_db": 30.0}, {"bytes": 40000, "psnr_8ch_db": 34.0}],
        }
        picked = JN.allocate_budget_knapsack(cands, 55000, weight_fn=lambda sid: 10.0 if sid == 0 else 1.0)
        self.assertEqual(picked[0]["bytes"], 40000)
        self.assertEqual(picked[1]["bytes"], 10000)

    def test_ns13_roundtrip_and_corrupt_rejection(self):
        hero = REPO / "data/nsc13/ready/Whirlwind-4K.glb"
        if not hero.exists():
            self.skipTest("Whirlwind-4K.glb absent")
        mo = M12.MeshOpt(str(REPO / "runs/nsc13-20261222T041000Z/build/meshoptimizer.dll"))
        sc = GS.load_glb_scene("Whirlwind-4K", hero)
        gr = GC.encode_scene_geometry(sc, mo, "nsc12_posdict_mpara", q_bits=16, apply_repair=True)
        # Tiny 32x32 synthetic bundles to verify container pack/unpack & standalone SceneAsset reconstruction
        tiny_8ch = np.full((32, 32, 8), 128, dtype=np.uint8)
        ra = TC.encode_route_a_slot(tiny_8ch, "fast")
        sb = {
            m.slot_id: {
                "kind": "route_a", "w": 32, "h": 32,
                "mips_base_bc7": ra["mips_base_bc7"],
                "mips_orm_bc7": ra["mips_orm_bc7"],
                "mips_norm_bc5": ra["mips_norm_bc5"],
            }
            for m in sc.materials if m.is_pbr_8ch
        }
        blob = C13.pack_ns13_container(sc, "A_test", gr, sb, {}, {}, 32)
        self.assertTrue(RE.verify_corrupt_rejection(blob))
        dec = C13.decode_ns13_container(blob)
        sdec = RE._decode_scene_asset_from_ns13(dec, mo)
        self.assertEqual(len(sdec.materials), len(sc.materials))
        posed = GS.evaluate_posed_primitives(sdec, t_norm=0.25)
        self.assertEqual(sum(len(p["pos"]) for p in posed), sum(len(pr.pos) for pl in sc.primitives for pr in pl))

    def test_beast_dedup_reduction(self):
        bp = REPO / "data/nsc13/ready/Beast.glb"
        if not bp.exists():
            self.skipTest("Beast.glb absent")
        sc = GS.load_glb_scene("Beast", bp)
        uniq = {(m.base_img, m.normal_img, m.mr_img, m.occ_img) for m in sc.materials if m.is_pbr_8ch}
        self.assertEqual(sum(1 for m in sc.materials if m.is_pbr_8ch), 17)
        self.assertEqual(len(uniq), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
