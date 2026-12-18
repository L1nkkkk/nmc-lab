import unittest

import numpy as np
from qpos import HEADER, decode, encode, stream_size


class QPosTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.f = np.array([[0, 1, 2]])

    def test_fixed_one_bit_vector(self):
        # XYZ values 000 100 010 in increasing bit order. Z has zero extent.
        blob = encode(self.v, self.f, 1)
        self.assertEqual(HEADER.size, 60)
        self.assertEqual(blob[60:], bytes([0x88, 0]))
        np.testing.assert_array_equal(decode(blob), self.v)

    def test_roundtrip_all_widths(self):
        v = np.random.default_rng(17).normal(size=(27, 3))
        f = np.arange(len(v)).reshape(-1, 3)
        for bits in range(1, 17):
            with self.subTest(bits=bits):
                blob = encode(v, f, bits)
                self.assertEqual(len(blob), stream_size(len(v), bits))
                self.assertEqual(len(blob), 60 + (len(v) * 3 * bits + 7) // 8)
                lo = v.min(axis=0)
                span = np.ptp(v, axis=0)
                maximum = (1 << bits) - 1
                expected = lo + np.rint((v - lo) / span * maximum) / maximum * span
                np.testing.assert_array_equal(decode(blob), expected)

    def test_unused_vertex_does_not_set_range(self):
        v = np.vstack([self.v, [-2.0, 4.0, 99.0]])
        result = decode(encode(v, self.f, 12))
        np.testing.assert_array_equal(result[:3], self.v)
        np.testing.assert_array_equal(result[-1], [0.0, 1.0, 0.0])

    def test_invalid_stream(self):
        valid = encode(self.v, self.f, 10)
        for invalid in (b"", valid[:58], valid[:-1], b"QPS0" + valid[4:], valid + b"x"):
            with self.assertRaises(ValueError):
                decode(invalid)
        for bits in (0, 17):
            with self.assertRaises(ValueError):
                encode(self.v, self.f, bits)
