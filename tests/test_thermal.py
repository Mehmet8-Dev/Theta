"""Request-boundary thermal decisions without device load."""
import unittest

from theta_model.runtime import ThermalPolicy


def report(window, limited):
    return dict(effective_window=window, thermal=dict(limited=limited))


class ThermalTests(unittest.TestCase):
    def test_decode_quarters_exclude_first_token_latency(self):
        result = ThermalPolicy.decode_quarters([10**9 + n for n in (0, 10, 20, 30, 50)])
        self.assertEqual(result["retained_pct"], 50)
        self.assertIsNone(ThermalPolicy.decode_quarters([1, 2, 3]))
        self.assertIsNone(ThermalPolicy.decode_quarters([1, 2, 3, 4, None]))

    def test_slowest_rank_caps_the_next_request_once(self):
        policy = ThermalPolicy("auto")
        policy.supported = True
        window, first = policy.select(4, False)
        policy.update([report(window, False), report(window, True)], first)
        self.assertEqual(first["effective"], 4)
        window, next_request = policy.select(4, False)
        self.assertEqual(window, 2)
        self.assertTrue(next_request["changed"])
        self.assertEqual(next_request["limited_ranks"], [1])
        policy.update([report(window, True), report(window, True)], next_request)
        self.assertEqual(policy.select(4, False)[0], 2)
        policy.update([report(2, False), report(2, False)], next_request)
        self.assertEqual(policy.select(4, False)[0], 4)

    def test_observe_and_legacy_keep_requested_width(self):
        for mode, supported in (("observe", True), ("off", True), ("auto", False)):
            policy = ThermalPolicy(mode)
            policy.supported = supported
            window, decision = policy.select(2, False)
            policy.update([report(window, True)], decision)
            self.assertEqual(policy.select(2, False)[0], 2)
            self.assertEqual(policy.select(2, True)[0], 1)

    def test_rank_disagreement_does_not_commit_a_new_policy(self):
        policy = ThermalPolicy("auto")
        policy.supported = True
        _, decision = policy.select(4, False)
        with self.assertRaisesRegex(ValueError, "thermal plan"):
            policy.update([report(4, True), report(2, False)], decision)
        self.assertEqual(policy.select(4, False)[0], 4)
