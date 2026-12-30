"""Correctness tests. Durations in planner tests are synthetic."""
import argparse
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_native_model import fixture
from theta_model.calibration import CostTable
from theta_model.gguf import Model, quantize
from theta_model.plan import balanced_ffn, schedule
from theta_model.runtime import Group


def event(op, ns, phase="decode", rows=1):
    return dict(op=op, layer=0, rows=[[i, 5, phase] for i in range(rows)],
                encode_ns=ns, upload_ns=0, admission_ns=0, ready_ns=None, queue_ns=4, invalid_timestamps=False,
                operators=[], write_bytes=0, readback_bytes=0, copy_bytes=0,
                mapped_in=0, mapped_out=0, host_copy_bytes=0, submit_ns=0,
                poll_ns=0, wait_ns=0, map_ns=0)


class Costs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tiny.gguf"
        fixture(self.path, dim=256, ffn=256)
        self.model = Model(self.path)
        self.spec = self.model.spec(32)
        self.table = CostTable(":memory:")
        self.addCleanup(self.table.close)
        self.key = dict(device="device", driver="1", kernel="a", backend="cpu", model="fixture")
        self.plan = dict(spec=self.spec, split=[], tensor_layout=None, cuts=[0, 4])

    def record(self, *events):
        self.table.record([self.key], self.plan,
                          [dict(rank=0, operator_profile=dict(dropped=0, events=events))])

    def lookup(self, **kwargs):
        key = dict(self.key, **kwargs)
        return self.table.lookup(key, self.spec, "decode", 8, 1)

    def test_median_versions_phases_and_nonoverlapping_wait(self):
        for ns in [10, 11, 10000]:
            self.record(event("attention", ns), dict(event("ffn", 1), ready_ns=24, wait_ns=19))
        self.record(event("ffn", 88, "prefill"), event("ffn", 77, rows=2))
        self.assertEqual(self.lookup()["layer_costs"]["0"]["256"], 31)
        self.assertTrue(self.lookup(driver="2")["stale_costs"])
        self.assertFalse(self.lookup(kernel="b")["layer_costs"])
        self.assertFalse(self.lookup(device="other")["layer_costs"])
        self.assertFalse(self.table.lookup(self.key, self.spec, "decode", 9, 1)["layer_costs"])

    def test_limited_devices_do_not_pollute_the_table(self):
        hot = dict(rank=0, thermal=dict(limited=True),
                   operator_profile=dict(dropped=0, events=[event("attention", 1)]))
        self.assertEqual(self.table.record([self.key], self.plan, [hot]), "thermal_limit")
        self.assertEqual(self.table.db.execute("SELECT count(*) FROM theta_cost_v1").fetchone()[0], 0)

    def test_atomic_rejection_of_truncated_peer(self):
        a = dict(rank=0, operator_profile=dict(dropped=0, events=[event("attention", 1)]))
        b = dict(rank=1, operator_profile=dict(dropped=1, events=[]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.table.record([self.key]*2, self.plan, [a, b])
        self.assertEqual(self.table.db.execute("SELECT count(*) FROM theta_cost_v1").fetchone()[0], 0)

    def test_exact_width_changes_split_without_extrapolating(self):
        profiles = [dict(gpu=False, budget=1 << 26, network_ns=0, ns=100) for _ in range(2)]
        for p, width in zip(profiles, (192, 64)):
            p["layer_costs"] = {str(i): {str(width): 3} for i in range(4)}
        layout, _, estimate = balanced_ffn(self.model, self.spec, profiles, None)
        self.assertEqual(layout["ffn_cuts"], [192]*4)
        self.assertEqual(estimate, 12)
        self.assertEqual(schedule(self.model, self.spec, profiles, False)[0], [0,2,4])
        profiles[1]["layer_costs"]["2"]["256"] = 999
        self.assertEqual(schedule(self.model, self.spec, profiles, False)[0], [0,3,4])

    def check_stage(self, backend):
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        target = self.path.with_name("packed.gguf")
        quantize(self.model, target, "Q8_0", binary)
        args = argparse.Namespace(android=[], ranks=1, apk=False, tensor=False,
            hub="127.0.0.1", context=32, backends=backend, profile=None, memory="128",
            hybrid=False, window=2, cost_table=self.path.with_suffix(".sqlite"),
            cost_context=4, cost_rows=2, cost_phase="decode", profile_position=3)
        with Group(Path(__file__).resolve().parents[1], binary, None, Model(target), args) as group:
            row = group.generate("a", 3, [("a",3)])
            self.assertEqual(row["tokens"], [4,4,4])
            self.assertEqual(row["batch"][0]["tokens"], row["tokens"])
            profile = row["profile"][0]
            capture = profile["operator_profile"]
            self.assertEqual(capture["dropped"], 0)
            self.assertTrue(capture["events"])
            self.assertTrue(all(r[2] == "decode" for e in capture["events"] for r in e["rows"]))
            if backend.startswith("vulkan"):
                self.assertGreater(profile["dag_resident_nodes"], 0)
                decoder = next(e for e in capture["events"] if e["op"] == "decoder")
                self.assertEqual(decoder["submits"], 1)
                self.assertIsNotNone(decoder["ready_ns"])
                self.assertIn("down", {m[0] for m in decoder["operators"]})
                saved = group.cost_table.lookup(group.identities[0], self.spec, "decode", 4, 2)
                self.assertEqual(len(saved["layer_costs"]), 4)
                self.assertEqual(saved["cost_sources"]["0"]["256"], "resident_kernel")
            if backend.startswith("cuda"):
                self.assertGreater(capture["totals"]["submits"], 0)
                self.assertGreater(capture["totals"]["mapped_in"], 0)
                self.assertGreater(capture["totals"]["mapped_out"], 0)
                self.assertEqual(capture["totals"]["readback_bytes"], 0)
                self.assertEqual(capture["totals"]["write_bytes"], 0)
            args.profile_position = None
            second = group.generate("a", 3, [("a",3)])
            self.assertEqual(second["tokens"], row["tokens"])
            self.assertNotIn("operator_profile", second["profile"][0])

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires native stage")
    def test_cpu(self):
        self.check_stage("cpu")

    @unittest.skipUnless(os.getenv("THETA_TEST_VULKAN") and os.getenv("THETA_STAGE_BIN"), "requires Vulkan")
    def test_vulkan(self):
        self.check_stage("vulkan:0")

    @unittest.skipUnless(os.getenv("THETA_TEST_CUDA") and os.getenv("THETA_STAGE_BIN"), "requires CUDA")
    def test_cuda(self):
        self.check_stage("cuda:0")

    @unittest.skipUnless(os.getenv("THETA_TEST_VULKAN") and os.getenv("THETA_STAGE_BIN"), "requires Vulkan")
    def test_two_rank_profiles_do_not_disable_reduction_or_tensor_chain(self):
        from unittest.mock import patch
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        fixture(self.path, dim=512, ffn=768)
        target = self.path.with_name("tensor.gguf")
        quantize(Model(self.path), target, "Q4_K_M", binary)
        args = argparse.Namespace(android=[], ranks=2, apk=False, tensor=True,
            hub="127.0.0.1", context=32, backends="vulkan:0", profile=None, memory="128",
            hybrid=False, window=1, profile_position=0)
        with patch("theta_model.runtime.stage_probe", return_value=dict(backend="vulkan:0", ns=1)):
            for args.tensor_sync, label in [("full","reduce"), ("ffn","tensor_layer")]:
                with Group(Path(__file__).resolve().parents[1], binary, None, Model(target), args) as group:
                    args.profile_position = 0
                    row = group.generate("a", 2)
                    self.assertEqual(row["tokens"], [4,4])
                    for profile in row["profile"]:
                        self.assertEqual(profile["gpu_reductions"], profile["all_reduce"])
                        capture = profile["operator_profile"]
                        self.assertEqual(capture["dropped"], 0)
                        samples = [e for e in capture["events"] if e["op"] == label]
                        self.assertTrue(samples)
                        self.assertTrue(all(e["submits"] == 1 for e in samples))
                        self.assertTrue(all(e["rows"] == [[0,0,"prefill"]] for e in samples))
                        if label == "reduce":
                            self.assertTrue(all(e["mapped_out"] == 2048 for e in samples))
                        else:
                            self.assertTrue(all(e["copy_bytes"] == 0 and e["mapped_out"] == 2052 for e in samples))
                        for name in ("copy_bytes", "host_copy_bytes", "readback_bytes"):
                            self.assertEqual(capture["totals"][name], 0, (label, name))
                    args.profile_position = 3
                    decoded = group.generate("a", 3)
                    self.assertEqual(decoded["tokens"], [4, 4, 4])
                    for profile in decoded["profile"]:
                        capture = profile["operator_profile"]
                        events = [e for e in capture["events"] if e["op"] != "logits"]
                        self.assertTrue(any(e["op"] == label for e in events))
                        for event in events:
                            self.assertEqual(event["rows"], [[0, 3, "decode"]])
                            for name in ("copy_bytes", "host_copy_bytes", "readback_bytes"):
                                self.assertEqual(event[name], 0, (label, event["op"], name))
