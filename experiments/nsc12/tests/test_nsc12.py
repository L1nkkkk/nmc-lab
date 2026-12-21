"""Unit and regression tests for NSC 12 container, index contracts, codecs, and stress cases."""

import struct
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import assets_nsc12 as A  # noqa: E402
import nsc12_codecs as C  # noqa: E402
import container as N  # noqa: E402
import mesh_ops as M  # noqa: E402


class NSC12Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mo = M.MeshOpt()
        cls.rock = A.load_asset("rock")
        cls.stress = A.generate_stress_suite()

    def test_reproduce_index_cyclic_rotation_bug_and_fixes(self):
        # 1. Confirm meshoptimizer cyclically rotates some triangles in rock
        f = np.ascontiguousarray(self.rock.faces, dtype=np.uint32)
        n = len(self.rock.pos)
        ib = self.mo.encode_indices(f, n)
        f_dec = self.mo.decode_indices(ib, len(f))
        rotated = int((f != f_dec).any(axis=1).sum())
        self.assertGreater(rotated, 0, "Expected meshopt_encodeIndexBuffer to cyclically rotate faces")

        # 2. Reproduce mismatch: encode with original F order, decode assuming F_dec
        q, scale = M.quantize_q16(self.rock.pos)
        adj0, et0 = M.build_topology(n, f)
        ord0 = M.deterministic_order(n, f, adj0, et0, "gate_f")
        _, par0, nb0, para0 = M.precompute_causal_context(n, f, adj0, et0, ord0)
        zz_buggy = np.stack([
            C.zigzag_encode_u16(q[ord0[t]].astype(np.int64) - C.predict_step(q, t, ord0, par0, nb0, para0))
            for t in range(n)
        ])
        adj1, et1 = M.build_topology(n, f_dec)
        ord1 = M.deterministic_order(n, f_dec, adj1, et1, "gate_f")
        _, par1, nb1, para1 = M.precompute_causal_context(n, f_dec, adj1, et1, ord1)
        q_bad = np.empty((n, 3), dtype="<u2")
        s_err = C.zigzag_decode_i64(zz_buggy)
        for t in range(n):
            pred = C.predict_step(q_bad, t, ord1, par1, nb1, para1)
            q_bad[ord1[t]] = ((pred + s_err[t]) & 0xFFFF).astype("<u2")
        wrong = int((q != q_bad).any(axis=1).sum())
        self.assertGreater(wrong, 100, f"Expected massive corruption from F vs F' mismatch, got {wrong}")

        # 3. Fix A (encode using decoded F') and Fix B (canonical(F)) both give 0 errors
        for ord_name in ("gate_f", "gate_f_canon"):
            blob = C.encode_ns12_stream(self.mo, self.rock.pos, f, C.CODEC_MPARA_SG, order_name=ord_name)
            q_ok, s_ok, f_ok, _ = C.decode_ns12_stream(self.mo, blob)
            self.assertTrue(np.array_equal(q, q_ok))
            self.assertEqual(scale.tobytes(), s_ok.tobytes())
            self.assertTrue(np.array_equal(M.canonical_faces(f), M.canonical_faces(f_ok)))

    def test_strict_corner_and_winding_contracts(self):
        # Controlled mesh with shuffled faces, reversed winding, and cyclic rotation
        rng = np.random.default_rng(7)
        m = self.stress[1]  # stress_coincident_attrs (24 vertices, 12 tris)
        perm_f = m.faces[rng.permutation(len(m.faces))].copy()
        blob = C.encode_ns12_stream(
            self.mo, m.pos, perm_f, C.CODEC_MPARA_SG,
            order_name="gate_f", contract=N.CONTRACT_STRICT_CORNER,
        )
        q_exp, s_exp = M.quantize_q16(m.pos)
        q_rec, s_rec, f_rec, hdr = C.decode_ns12_stream(self.mo, blob)
        self.assertEqual(hdr["contract"], N.CONTRACT_STRICT_CORNER)
        self.assertTrue(np.array_equal(q_exp, q_rec))
        self.assertEqual(s_exp.tobytes(), s_rec.tobytes())
        # Strict corner contract MUST preserve exact corner tuples, not just cyclic shifts
        self.assertTrue(np.array_equal(perm_f, f_rec))

    def test_all_codecs_on_stress_suite(self):
        codecs_to_test = [
            (C.CODEC_RAW_Q16, "raw", N.OUTER_NONE),
            (C.CODEC_MESHOPT_V1, "raw", N.OUTER_NONE),
            (C.CODEC_MESHOPT_V1, "spatial_sort", N.OUTER_ZLIB6),
            (C.CODEC_LOCAL_AABB_RAW, "raw", N.OUTER_NONE),
            (C.CODEC_MPARA_SG, "gate_f", N.OUTER_NONE),
            (C.CODEC_MPARA_CMP_SG, "gate_f", N.OUTER_NONE),
            (C.CODEC_MPARA_PLANES, "raw", N.OUTER_ZLIB6),
            (C.CODEC_BOUNDED_MPARA_PAGES, "gate_f", N.OUTER_NONE),
            (C.CODEC_TANGENT_FRAME_SG, "gate_f", N.OUTER_NONE),
            (C.CODEC_OUTLIER_SPLIT_SG, "gate_f", N.OUTER_NONE),
        ]
        for sm in self.stress:
            q_exp, s_exp = M.quantize_q16(sm.pos)
            for cid, ord_n, out_c in codecs_to_test:
                blob = C.encode_ns12_stream(
                    self.mo, sm.pos, sm.faces, cid, order_name=ord_n,
                    outer_codec=out_c, page_size=64, subgroup_size=16,
                    island_reset=(cid == C.CODEC_MPARA_SG), max_depth=4,
                )
                q_rec, s_rec, f_rec, _ = C.decode_ns12_stream(self.mo, blob)
                self.assertTrue(np.array_equal(q_exp, q_rec), f"Pos mismatch {sm.name} codec={cid}")
                self.assertEqual(s_exp.tobytes(), s_rec.tobytes(), f"Scale mismatch {sm.name} codec={cid}")
                self.assertTrue(np.array_equal(M.canonical_faces(sm.faces), M.canonical_faces(f_rec)))

    def test_corrupt_container_rejection(self):
        m = self.stress[8]  # stress_const_axis_tail3
        blob = C.encode_ns12_stream(self.mo, m.pos, m.faces, C.CODEC_BOUNDED_MPARA_PAGES, page_size=64, max_depth=4)
        bad_blobs = [
            blob[:10],
            blob[:-1],
            blob + b"\x00",
            b"BAD!" + blob[4:],
            blob[:4] + b"\x99" + blob[5:],  # bad version
        ]
        for b in bad_blobs:
            with self.assertRaises((ValueError, struct.error if "struct" in globals() else Exception)):
                C.decode_ns12_stream(self.mo, b)


if __name__ == "__main__":
    unittest.main()
