"""Android session admission without a device, model upload or allocation."""

import unittest

from theta_model.android import model_allocation, session_limit


class AndroidBudget(unittest.TestCase):
    def test_version_and_bounds(self):
        for amount in (32, 512, 513, 1024):
            self.assertEqual(session_limit(f"v2:{amount}".encode()), amount << 20)
        for invalid in (b"512", b"v2:0", b"v2:-1", b"v2:2147483648", b"v2:31"):
            with self.assertRaises(ValueError):
                session_limit(invalid)

    def test_activation_network_and_local_kv_are_charged_once(self):
        plan = {
            "spec": {"dim": 2048, "heads": 32, "kv": 4, "context": 128, "ffn": 5632},
            "cuts": [0, 16, 22],
            "weights": [[], [{"kind": 1, "cols": 2048, "rows": 256}]],
        }
        parts = model_allocation(plan, 1, True, 512 << 20)
        self.assertEqual(parts["weights"], 4 * 2048 * 256)
        self.assertEqual(parts["kv"], 8 * 128 * 64 * 4 * 6)
        self.assertGreater(parts["workspace"], 0)
        self.assertGreater(parts["rx"], 0)
        self.assertEqual(parts["rx"], parts["tx"])
        exact = sum(parts.values())
        self.assertEqual(model_allocation(plan, 1, True, exact), parts)
        with self.assertRaisesRegex(ValueError, "shared memory"):
            model_allocation(plan, 1, True, exact - 1)
