import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blocks import MODES, decode, encode, quantize


class LocalTests(unittest.TestCase):
    def test_wrap_and_last_short_block(self):
        q = np.random.default_rng(111).integers(0, 65536, (257, 3), dtype="<u2")
        q[::2, 0] = 65535
        q[1::2, 0] = 0
        scale = np.arange(6, dtype="f")
        for i in range(len(MODES)):
            for n in (1, 64, 65, 257):
                payload = encode(q[:n], scale, 64, [i] * ((n + 63) // 64), 6)
                actual, params = decode(payload)
                self.assertTrue(np.array_equal(actual, q[:n]))
                self.assertEqual(params.tobytes(), scale.tobytes())

    def test_constant_axis_and_bad_lengths(self):
        q, scale = quantize(np.ones((65, 3), dtype="f"))
        self.assertEqual(q.max(), 0)
        payload = encode(q, scale, 64, [3, 4], 6)
        for corrupt in [payload[:-1], payload + b"?", b"bad!" + payload[4:]]:
            with self.assertRaises(ValueError):
                decode(corrupt)


if __name__ == "__main__":
    unittest.main()
