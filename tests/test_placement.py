"""Deterministic placement decisions; device probes are stubbed."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_groups import options, Replica
from theta_model.groups import Router
from theta_model.runtime import read
from tests.test_native_model import fixture
from theta_model.gguf import Model
from theta_model.optimizer import accuracy, rank_plans, transfer
from theta_model.placement import session, transition
from theta_model.plan import TensorBudgetError


def worker(ns, **kwargs):
    return dict(dict(ns=ns, network_ns=1, budget=128 << 20, gpu=False), **kwargs)


class Placement(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/"tiny.gguf"
        fixture(self.path, dim=32, ffn=64)
        self.model = Model(self.path)
        self.spec = self.model.spec(32)

    def rank(self, *ps, **options):
        return rank_plans(self.model,self.spec,ps,**options)

    def test_four_families_and_exclusion(self):
        ref = self.rank(worker(100000),worker(100000))
        self.assertEqual({c["mode"] for c in ref["candidates"]},{"full","ffn","pipeline","single"})
        self.assertEqual(ref["selected"]["mode"], "full")
        result = self.rank(worker(100000),worker(1000000,network_ns=100000),
                           worker(1,budget=1),worker(100000))
        self.assertEqual(result["selected"]["workers"],[0,3])
        self.assertEqual(result["excluded"],[1,2])
        self.assertGreater(result["rejected"]["memory"],0)
        with self.assertRaises(TensorBudgetError):
            self.rank(worker(1,budget=1))

    def test_per_layer_ffn_alignment_and_memory(self):
        widths = [16, 48, 32, 16]
        left = {str(i): {str(w): 10} for i, w in enumerate(widths)}
        right = {str(i): {str(64-w): 20} for i, w in enumerate(widths)}
        decision = self.rank(worker(100000, layer_costs=left),
                             worker(100000, layer_costs=right), modes=["ffn"])
        selected = decision["selected"]
        self.assertEqual(selected["layout"]["ffn_cuts"], widths)
        self.assertEqual(selected["compute_ns"], 80)
        for mem in selected["memory"]:
            self.assertEqual(mem["total"], sum(v for k, v in mem.items() if k != "total"))

    def test_migration_cost_and_double_residency(self):
        ps = [worker(300),worker(20)]
        before = self.rank(worker(10),worker(500),modes=["single"])
        after = self.rank(*ps,modes=["single"])
        self.assertEqual(transition(before,after,ps,1,10000),"migration_cost")
        self.assertEqual(transition(before,after,ps,100,10000),"prepare")
        ps = [worker(100000,budget=24<<20)]*2
        self.assertEqual(transition(before,self.rank(*ps),ps,10,0),"overlap_budget")

    def test_changed_cut_requires_amortization(self):
        ps = [worker(100000), worker(100000)]
        before = self.rank(*ps)
        after = self.rank(worker(100001), worker(100002))
        before["selected"]["id"] = "different-cut"
        self.assertEqual(transition(before, after, ps, 1, 10**9), "migration_cost")

    def test_loaded_router_avoids_slow_replica(self):
        replicas = [Replica(), Replica()]
        for r, ns in zip(replicas, [500, 10]):
            r.placement = dict(selected=dict(predicted_ns=ns))
            r.resume.set()
        router = Router(replicas)
        try:
            self.assertEqual(router.submit("a", 1)["group"], 1)
            self.assertFalse(replicas[0].started.is_set())
        finally:
            router.close()

    def test_generation_and_direction_bound_transfer(self):
        p = worker(1,route="wifi-1",links={"1":{"route":["wifi-1","wifi-2"],
                 "decode":{"128":{"encode":2,"copy":3,"wire":5,"decode":7}}}})
        ps = [p, worker(1,route="wifi-2")]
        self.assertEqual(transfer(ps,0,1,128,"decode"),17)
        self.assertNotEqual(transfer(ps,1,0,128,"decode"),17)
        ps[1]["route"]="usb"
        self.assertNotEqual(transfer(ps,0,1,128,"decode"),17)

    def test_no_false_regret_when_no_reference(self):
        c = dict(id="a",predicted_ns=90)
        self.assertIsNone(accuracy(c,{}))
        self.assertIsNone(accuracy(c,{"a":[100]})["regret_pct"])
        result = accuracy(c,{"a":[90,100,120],"b":[80]})
        self.assertAlmostEqual(result["prediction_error_pct"],-10)
        self.assertEqual(result["regret_pct"],25)

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"),"requires stage executable")
    @patch("theta_model.runtime.stage_probe",return_value=dict(backend="cpu:theta",ns=1))
    def test_boundary_reconfiguration_and_rollback(self, probe):
        path = self.root/"costs.json"
        def update(x,y):
            path.write_text(json.dumps([dict(ns=n,migration_ns=0,network_ns=1000000) for n in (x,y)]))
        update(100,900)
        args = options("run","--ranks","2","--optimize","--context","32","--memory","128",
                       "--profile",str(path),"--window","1")
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        with session(Path.cwd(),binary,None,self.model,args) as g:
            args.placement_history = self.root/"history.sqlite"
            a = g.generate("a",3)
            self.assertEqual(a["placement"]["selected"]["workers"],[0])
            update(900,100)
            def corrupt_manifest(job, *args, **kwargs):
                event = read(job, *args, **kwargs)
                if event.get("stages") and "manifest" in event["stages"][0]:
                    event["stages"][0]["manifest"] = "invalid"
                return event
            with patch("theta_model.runtime.read", side_effect=corrupt_manifest):
                b = g.generate("a",3)
                self.assertEqual(b["placement"]["generation"],1)
                self.assertTrue(b["placement"]["action"].startswith("rollback"))
            c = g.generate("a",3)
            self.assertEqual(c["tokens"],a["tokens"])
            self.assertEqual(c["placement"]["generation"],2)
            self.assertEqual(c["placement"]["selected"]["workers"],[1])
            self.assertEqual(c["placement"]["accuracy"]["compared"],2)
            self.assertTrue(all(row["manifest"]==g.digest for row in g.ready))
            path.write_text(json.dumps([dict(ns=900, route="new"), dict(ns=100, route="new")]))
            self.assertEqual(g.generate("a",3)["placement"]["accuracy"]["compared"], 1)
            path.write_text(json.dumps([dict(unavailable=True)]*2))
            with self.assertRaisesRegex(ValueError, "No safe placement"):
                g.generate("a",3)

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"),"requires stage executable")
    @patch("theta_model.runtime.stage_probe",return_value=dict(backend="cpu:theta",ns=100000))
    def test_requested_tensor_never_drops_peer(self,probe):
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        args = options("run","--ranks","2","--optimize","--context","32","--tensor",
                       "--memory","128","--window","1")
        for sync in ("full","ffn","layers"):
            args.tensor_sync = sync
            with session(Path.cwd(),binary,None,self.model,args) as g:
                self.assertEqual(g.n,2)
                self.assertEqual(g.generate("a",3)["tokens"],[4]*3)
                second = g.generate("a",3)
                self.assertEqual(second["placement"]["action"], "unchanged")
                if sync != "layers":
                    self.assertEqual(len(g.plan["layer_placement"]), 4)
                    self.assertTrue(all(e["reductions"] == (2 if sync == "full" else 1)
                                        for e in g.plan["layer_placement"]))


class CollectiveSelection(unittest.TestCase):
    def test_only_selects_algorithms_with_current_directional_observations(self):
        from theta_model.collective import select

        routes = [[str(i)] for i in range(4)]
        profiles = [
            dict(route=route, links={
                str(j): dict(route=[route, peer], decode={"44": {"wire": 100},
                                                         "12": {"wire": 3},
                                                         "8": {"wire": 2}})
                for j, peer in enumerate(routes) if i != j
            }) for i, route in enumerate(routes)
        ]
        chosen, estimates = select(profiles, 11)
        self.assertEqual(chosen, "ring")
        self.assertLess(estimates["ring"], estimates["direct"])
        profiles[1]["links"]["2"]["route"] = [["old"], routes[2]]
        chosen, estimates = select(profiles, 11)
        self.assertNotIn("ring", estimates)
        self.assertEqual(chosen, "recursive")
        profiles[0]["links"]["1"].clear()
        self.assertEqual(select(profiles, 11)[0], "direct")
