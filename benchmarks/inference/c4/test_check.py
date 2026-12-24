import struct
import unittest

from check import compare


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.ref = bytes((10 * 2 * 64 + 512) * 4)

    def test_reports_first_divergent_layer_and_token(self):
        trace = bytearray(self.ref)
        struct.pack_into("<f", trace, (5 * 128 + 67) * 4, 0.5)
        with self.assertRaisesRegex(ValueError, "layer 2 mlp token 1 index 3"):
            compare(trace, self.ref, 2, 0)

    def test_rejects_truncation_and_nonfinite_logits(self):
        with self.assertRaisesRegex(ValueError, "length"):
            compare(self.ref[:-4], self.ref, 2, 0)
        for value in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "logits"):
                compare(self.ref[:-4]+struct.pack("<f", value), self.ref, 2, 0)

    def test_top5_must_match_even_inside_tolerance(self):
        with self.assertRaisesRegex(ValueError, "top-5"):
            compare(self.ref[:-4]+struct.pack("<f", 1e-6), self.ref, 2, 0)
