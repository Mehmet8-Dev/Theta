import unittest
from run import summarize


class ReportTests(unittest.TestCase):
    def test_nearest_rank_excludes_warmup(self):
        rows = [[0, 999, 999, 999]] + [[i, i, 1, 2] for i in range(100, 0, -1)]
        result = summarize(rows, 1, 100, None, 101)
        self.assertEqual(result["latency_ns"], {"p50": 50, "p95": 95, "p99": 99})
        self.assertEqual((result["udp_tx_bytes"], result["udp_rx_bytes"]), (100, 200))

    def test_timeout_counts_only_started_rounds(self):
        result = summarize([[0, 42, 1, 1]], 0, 10, "timeout", 2)
        self.assertEqual((result["attempted"], result["failed"], result["skipped"]), (2, 1, 8))
        self.assertEqual(result["latency_ns"]["p99"], 42)

    def test_setup_and_warmup_failure_have_no_percentiles(self):
        for warm, started in [(0, 0), (1, 1)]:
            result = summarize([], warm, 10, "failed", started)
            self.assertIsNone(result["latency_ns"])
            self.assertEqual(result["attempted"], 0)
            self.assertEqual(result["skipped"], 10)
