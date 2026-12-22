"""Small data-free regression tests. The smoke run additionally requires Beast and meshoptimizer."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch
import codec14 as C
import mesh14 as M
from network14 import Surface, MODES
from render14 import metrics


class TestSurface(unittest.TestCase):
    def test_shared_edge_and_prefix(self):
        p = M.GS.PrimitiveMesh(0, 0, "quad", 0, np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], "f4"),
            np.array([[0, 1, 2], [1, 3, 2]], "u4"), None, np.zeros((4, 2), "f4"), None, None, None, None, False)
        mid, r, f = M.refine(p, 1)
        near, r2, f2 = M.refine(p, 2)
        self.assertEqual((len(mid.pos), len(mid.faces), len(near.faces)), (9, 8, 32))
        self.assertEqual(int((r > 0).sum()), 1)
        np.testing.assert_array_equal(f2[:9], f)
        np.testing.assert_array_equal(r2[:9], r)
        self.assertTrue(np.all(M.normals(near.pos, near.faces)[:, 2] > .99))

    def test_skin(self):
        j = np.array([[3, 4, 0, 0], [4, 7, 0, 0]], "u2")
        w = np.array([[.25, .75, 0, 0], [.5, .5, 0, 0]], "f4")
        joints, weights = M.skin_midpoint(j, w, np.array([[0, 1]]))
        self.assertEqual(joints[0, :3].tolist(), [4, 7, 3])
        np.testing.assert_allclose(weights[0], [.625, .25, .125, 0])

    def test_gradient_and_init(self):
        nets = {}
        for k in MODES:
            torch.manual_seed(7)
            nets[k] = Surface(k, 1, 4, 8, 16)
        uv = torch.rand(10, 2)
        g = torch.zeros(10, dtype=torch.long)
        x = torch.randn(10, 23)
        ref = nets["joint"]
        for k, net in nets.items():
            torch.testing.assert_close(net.geo[0].weight, ref.geo[0].weight)
            if k != "split2":
                torch.testing.assert_close(net.displacement(uv, g, x), ref.displacement(uv, g, x))
                torch.testing.assert_close(net.material(uv, g), ref.material(uv, g))
            net.material(uv, g).sum().backward()
            self.assertEqual(net.low.grad is None, k == "stop")
            net.zero_grad(set_to_none=True)
            net.displacement(uv, g, x).sum().backward()
            self.assertEqual(net.low.grad is None, k in ("sep", "split2"))
        self.assertNotEqual(nets["sep"].geo_low.data_ptr(), nets["sep"].low.data_ptr())

    def test_guard(self):
        a = np.eye(3, dtype="f4")
        p, raw, fixed = M.limit_motion(a, a[::-1], np.array([[0, 1, 2]]))
        self.assertEqual(raw, 1)
        self.assertGreater(fixed, 0)
        self.assertGreater(p[0, 0], p[0, 2])

    def test_metrics(self):
        a = np.full((64, 64, 4), 255, "u1")
        a[::2, :, :3] = 0
        b = a.copy()
        b[:, :, :3] = 128
        self.assertAlmostEqual(metrics(a, a)["edge_corr"], 1.)
        self.assertLess(metrics(a, b)["sharp_ratio"], .01)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"a.n14"
            sizes = C.pack(path, {}, {"test": C.freeze({"v": np.arange(17)})})
            self.assertEqual(sum(sizes.values()), path.stat().st_size)
            self.assertEqual(C.unpack(path)[1]["test"]["v"][-1], 16)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                C.unpack(path)


if __name__ == "__main__":
    unittest.main()
