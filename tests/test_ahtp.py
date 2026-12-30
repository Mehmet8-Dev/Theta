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

    def test_rotated_pairs_and_per_rank_counters(self):
        from benchmarks.inference.ahtp import counters, schedule
        cases = ["phone", "phone2", "pipeline", "tp50", "tp75"]
        order = list(schedule(cases, 5))
        self.assertEqual([case for _, case in order[::5]], cases)
        self.assertEqual(len(set(order)), 25)
        reports = [dict(all_reduce=4576, replicated_attention=False, activation_tx={"bytes": 37486592}) for _ in range(2)]
        row = dict(profile=reports, input_ids=[0]*5, tokens=[1]*100)
        audit = counters(row)
        self.assertTrue(audit["valid"])
        self.assertEqual(audit["fp32_bytes_per_direction"], 37486592)
        reports[1]["activation_tx"]["bytes"] -= 1
        self.assertFalse(counters(row)["valid"])
        reports[1]["activation_tx"]["bytes"] += 1
        reports[1]["all_reduce"] -= 1
        self.assertFalse(counters(row)["valid"])

    def test_exchange_clock_domains_and_copy_accounting(self):
        def span(op, start, duration, **extra):
            return dict(op=op, start_ns=start, duration_ns=duration, layer=1, bytes=8, **extra)
        def profile(rank, events):
            return dict(rank=rank, epoch=2, trace=dict(position=3, dropped=0, events=events))
        gpu = dict(copy_bytes=8, readback_bytes=8, write_bytes=16, wait_ns=2)
        a = profile(0, [span("gpu_host", 1, 3, gpu=gpu), span("ffn", 0, 5),
                        span("send", 5, 2, step=8, accepted_offset_ns=1)])
        b = profile(1, [span("receive_wait", 10000, 9, step=8, receive_offsets_ns=[4, 7])])
        result = critical_path([a, b])
        x = result["exchanges"][0]
        self.assertEqual((x["gpu_host_ready_ns"], x["tx_accepted_ns"], x["rx_done_ns"]), (4, 6, 10009))
        self.assertEqual((x["wait_first_ns"], x["payload_ns"], x["verify_ns"]), (4, 3, 2))
        self.assertEqual(result["ranks"][0]["gpu_by_op"]["gpu_host"]["copy_bytes"], 8)
        self.assertEqual(result["service_ns"], 7)
        b["trace"]["events"][0]["step"] = 7
        with self.assertRaisesRegex(ValueError, "step"):
            critical_path([a, b])

    def test_delay_delta_requires_matching_workload(self):
        from benchmarks.inference.ahtp_net import annotate
        base = dict(rank=0, mode="chain", bytes=4096, rounds=22, sample=1,
                    delay_ms=0, elapsed_ns=20, receive_ns=15)
        delayed = dict(base, delay_ms=1, elapsed_ns=29, receive_ns=21)
        result = list(annotate([base, delayed]))[-1]
        self.assertEqual((result["elapsed_delta_ns"], result["receive_delta_ns"]), (9, 6))
        with self.assertRaisesRegex(ValueError, "Missing"):
            list(annotate([base, dict(delayed, rounds=44)]))
