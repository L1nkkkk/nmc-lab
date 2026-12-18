"""Run with python -m unittest -v from the directory containing this file."""

import unittest

import numpy as np
from bounds import bracket
from mesh_eval import evaluate
from pilot import controls
from views import compare


class FidelityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {name: (a, b, track, seams) for name, a, b, track, seams in controls()}
        cls.d = {
            name: evaluate(a, b, track=track, seams=seams, samples=20000)
            for name, (a, b, track, seams) in cls.cases.items()
        }

    def test_identical_surface(self):
        for case in ["identity", "face_order", "same_surface", "slide", "winding"]:
            self.assertLess(self.d[case]["sampled_max_lower_estimate_ppm"], 1e-6)
            self.assertEqual(self.d[case]["thresholds"][1]["f_score"], 1.0)
        self.assertEqual(self.d["face_order"]["correspondence"]["index_winding_reversals"], 0)

    def test_culling(self):
        w = self.cases["winding"][:2]
        front = [np.array([0.0, 0.0, 1.0])]
        self.assertAlmostEqual(next(compare(*w, front, 128, True))["iou"], 0.5, delta=0.02)
        self.assertEqual(next(compare(*w, front, 128, False))["iou"], 1)
        self.assertEqual(self.d["winding"]["correspondence"]["index_winding_reversals"], 1)
        self.assertEqual(self.d["winding"]["correspondence"]["normal_ge90_count"], 1)

    def test_translation(self):
        r = self.d["translate"]
        expected = 1000 / np.sqrt(2)
        self.assertAlmostEqual(r["correspondence"]["area_correspondence_rms_ppm"], expected)
        self.assertAlmostEqual(r["symmetric_area_rms_ppm"], expected)
        self.assertEqual([q["f_score"] for q in r["thresholds"]], [0.0, 0.0, 1.0])

    def test_inside_correspondence(self):
        self.assertAlmostEqual(
            self.d["slide"]["correspondence"]["area_correspondence_rms_ppm"], 50000
        )
        self.assertGreater(self.d["slide"]["correspondence"]["max_displacement_ppm"], 140000)

    def test_local_defects(self):
        self.assertEqual(self.d["collapse"]["correspondence"]["new_degenerates"], 1)
        self.assertEqual(self.d["collapse"]["correspondence"]["regular_surface_upper_ppm"], None)
        self.assertEqual(self.d["crossing"]["correspondence"]["new_intersection_pairs"], 2)
        self.assertAlmostEqual(
            self.d["split_seam"]["correspondence"]["max_gap_growth_ppm"], 200 / np.sqrt(2)
        )
        self.assertEqual(self.d["sliver_flip"]["correspondence"]["normal_max_deg"], 180.0)
        self.assertEqual(self.d["sliver_flip"]["correspondence"]["index_winding_reversals"], 0)
        self.assertEqual(self.d["sliver_flip"]["correspondence"]["margin_unproved_faces"], 1)

    def test_small_parts(self):
        r = self.d["extra_piece"]
        self.assertEqual(r["decoded"]["vertex_connected_components"], 2)
        self.assertAlmostEqual(r["sampled_max_lower_estimate_ppm"], 1e5 / np.sqrt(2))

    def test_missing_surface(self):
        r = self.d["one_hole"]
        self.assertEqual(r["decoded"]["boundary_edges"] - r["reference"]["boundary_edges"], 3)
        self.assertLess(r["thresholds"][1]["recall"], 1.0)
        self.assertEqual(r["thresholds"][1]["precision"], 1.0)
        self.assertLess(r["worst_direction_p99_ppm"], 1e-6)
        z = bracket(*self.cases["one_hole"][:2], gap_ppm=10)
        truth = 0.025 * (np.sqrt(2) - 1) * 1e6
        self.assertLessEqual(z["lower_ppm"], truth)
        self.assertLessEqual(truth, z["upper_ppm"])
        self.assertTrue(z["tolerance_reached"])
        self.assertFalse(bracket(*self.cases["one_hole"][:2], budget=800)["tolerance_reached"])

    def test_reconnect(self):
        self.assertGreater(self.d["reconnect"]["symmetric_area_rms_ppm"], 40000)
        res = evaluate(*self.cases["reconnect"][:2], track="fixed", samples=10)
        self.assertFalse(res["correspondence"]["matched"])

    def test_unused(self):
        v, f = self.cases["identity"][0]
        a = (np.vstack((v, [100.0, 0, 0])), f)
        r = evaluate(a, a, track="fixed", samples=100)
        self.assertAlmostEqual(r["reference_diagonal"], np.sqrt(2))
        self.assertEqual(r["reference"]["unused_vertices"], 1)

    def test_invalid(self):
        v, f = self.cases["identity"][0]
        for bad in [(v, f + 100), (v, f - 1), (v * np.nan, f), (v, f.astype(float)), (v * 0, f)]:
            with self.assertRaises(ValueError):
                evaluate((v, f), bad, samples=10)

    def test_repeat(self):
        a, b = self.cases["translate"][:2]
        self.assertEqual(evaluate(a, b, samples=50), evaluate(a, b, samples=50))

    def test_surface_upper(self):
        for r in self.d.values():
            q = r["correspondence"]
            if q and q["regular_surface_upper_ppm"] is not None:
                self.assertLessEqual(
                    r["sampled_max_lower_estimate_ppm"], q["regular_surface_upper_ppm"] + 1e-6
                )


if __name__ == "__main__":
    unittest.main()
