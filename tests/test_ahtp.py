"""AHTP analysis keeps rank clocks independent and rejects divergent runs."""

import unittest

from benchmarks.inference.ahtp import summarize
from benchmarks.inference.ahtp_path import critical_path


class Analysis(unittest.TestCase):
    def test_overhead_uses_untraced_baseline(self):
        row = {
            "total_s": 2,
            "matches_reference": True,
            "traced": False,
            "ttft_s": 1,
            "decode_tps": None,
            "interval_s": {k: None for k in ("p50", "p95", "p99")},
        }
        measured = dict(row, traced=True, total_s=3)
        self.assertEqual(summarize([row, measured])["trace_delta_pct"], 50)
        self.assertIsNone(summarize([row])["median_decode_tps"])
        measured["matches_reference"] = False
        self.assertFalse(summarize([row, measured])["comparable"])

    def test_remote_clock_offset_and_nested_gpu_do_not_inflate_path(self):
        def profile(rank, offset, ops):
            events = []
            for op, start, duration in ops:
                events.append(
                    {
                        "op": op,
                        "start_ns": offset + start,
                        "duration_ns": duration,
                        "layer": 0,
                        "bytes": 4,
                    }
                )
            return {
                "epoch": 1,
                "rank": rank,
                "trace": {"position": 1, "dropped": 0, "events": events},
            }

        a = profile(
            0,
            10,
            [("send", 0, 1), ("receive_wait", 1, 20), ("logits", 21, 3), ("token_sync", 24, 2)],
        )
        b = profile(
            1,
            900000,
            [("receive_wait", 0, 6), ("gpu_matvec_host", 7, 3), ("ffn", 6, 9), ("send", 15, 2)],
        )
        result = critical_path([a, b])
        self.assertEqual(result["service_ns"], 15)
        self.assertEqual(result["residual_ns"], 9)
        self.assertEqual(result["top_three"][0]["rank"], 1)
        b["trace"]["events"][-1]["bytes"] = 8
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            critical_path([a, b])
