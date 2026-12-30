import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.test_groups import options
from tests.test_native_model import fixture
from theta_model.gguf import Model
from theta_model.placement import session
from theta_model.recovery import Journal
from theta_model.runtime import read
from theta_model.usb import usb_graph


class Topology(unittest.TestCase):
    @patch("theta_model.usb.usb_route")
    def test_each_tether_requires_unique_addresses(self, route):
        route.side_effect = [("10.0.0.1","10.0.0.2"),("10.0.1.1","10.0.1.2")]
        self.assertEqual(len(usb_graph(["a","b"])), 2)
        route.side_effect = [("10.0.0.1","10.0.0.2")]*2
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            usb_graph(["a","b"])

    @patch("theta_model.usb.subprocess.check_output")
    def test_direct_phone_routes(self, shell):
        replies = ["1: usb0 inet 10.1.1.1/24", "2: rndis0 inet 10.1.1.2/24",
                   "10.1.1.2 dev usb0 src 10.1.1.1", "10.1.1.1 dev rndis0 src 10.1.1.2"]
        shell.side_effect = replies
        self.assertEqual(usb_graph(["a","b"],True), {"b":("10.1.1.1","10.1.1.2")})
        shell.side_effect = replies[:3]+[replies[-1].replace("rndis0","wlan0")]
        with self.assertRaises(ValueError):
            usb_graph(["a","b"],True)

    def test_confirmed_prefix_is_not_reencoded_or_delivered_twice(self):
        journal = Journal([1,7],3,[dict(input=[2],count=1)])
        journal.commit(0,8)
        journal.commit(1,9)
        journal.rows[1].finished=True
        from unittest.mock import Mock
        group = Mock()
        group.generate.return_value={"tokens":[4,5]}
        row=journal.restore(group,0,1)
        group.generate.assert_called_once_with(None,2,replay_ids=[1,7,8])
        self.assertEqual(row["tokens"],[8,4,5])
        self.assertEqual(row["batch"][0]["tokens"],[9])
        with self.assertRaises(ValueError):
            journal.commit(1,10)


@unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires a native stage")
class NativeTCP(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"tiny.gguf"
        fixture(self.path, dim=32, ffn=64)
        self.model = Model(self.path)
        self.binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        probe = patch("theta_model.runtime.stage_probe",return_value=dict(backend="cpu:theta", ns=100000))
        probe.start()
        self.addCleanup(probe.stop)

    def group(self, n, *extra):
        args=options("run","--ranks",str(n),"--optimize","--tensor","--context","32",
                     "--memory","128","--window","1","--tensor-sync","ffn",
                     "--pin-workers",",".join(map(str,range(n))),*extra)
        return session(Path.cwd(),self.binary,None,self.model,args)

    def test_offline_fallback_preserves_indices_and_pins(self):
        args=options("run","--usb-tether","--android","gone","--context","32","--memory","128")
        args.offline=("gone",)
        with session(Path.cwd(),self.binary,None,self.model,args) as g:
            self.assertEqual(g.devices,[None])
            for _ in range(2):
                self.assertEqual(g.generate("a",2)["placement"]["selected"]["workers"],[0])
        args.pin_workers=[0,1]
        with self.assertRaises(ValueError):
            with session(Path.cwd(),self.binary,None,self.model,args):
                self.fail("A disconnected pinned worker was silently replaced")

    def test_returning_phone_failed_admission_keeps_serving(self):
        args=options("run","--usb-tether","--android","phone","--context","32","--memory","128")
        args.offline=("phone",)
        with session(Path.cwd(),self.binary,None,self.model,args) as g:
            g.generate("a",2)
            original=g.active
            g.disconnected["phone"]=dict(g.base_profiles[0], ns=1, migration_ns=0)
            with patch("theta_model.usb.usb_route",return_value=("10.0.0.1","10.0.0.2")), \
                 patch("theta_model.placement.Group",side_effect=ValueError("route changed")) as setup:
                result=g.generate("a",2)
                setup.assert_called_once()
                self.assertEqual(setup.call_args.args[-1].offline,())
            self.assertEqual(result["placement"]["action"],"rollback:ValueError")
            self.assertIs(g.active,original)
            self.assertEqual(g.args.offline,("phone",))
            self.assertEqual(g.generate("a",2)["tokens"],[4,4])

    def test_manual_and_grouped_sums(self):
        for n in (2,3,4):
            with self.subTest(n=n), self.group(n,*(["--tensor-percent","25"] if n==2 else [])) as g:
                self.assertEqual(g.n,n)
                result=g.generate("a",3)
                self.assertEqual(result["tokens"],[4]*3)
                from theta_model.transport_metrics import record
                metadata = record(g,result,"test")
                self.assertEqual(len(metadata["workers"]),n)
                self.assertEqual(len(metadata["model_hash"]),64)
                self.assertTrue(all(r["ack_with_seal"] for r in result["profile"]))
                self.assertIn("decode_transport",result["profile"][0])
                self.assertEqual(g.generate("a",2)["tokens"],[4]*2)
                if n==2:
                    self.assertEqual(g.plan["tensor_layout"]["ffn_cuts"],[16]*4)

    def test_disconnect_after_ack_replays_exact_prefix(self):
        with self.group(2) as g:
            old = g.digest
            original = g.jobs[0]
            # Exercise the USB recovery policy with real loopback stages and a
            # simulated route provider. Physical USB validation is separate.
            g.active.usb_peer = True
            events=[]
            def disconnect(proc,*args,**kwargs):
                event=read(proc,*args,**kwargs)
                if proc is original and "token" in event:
                    events.append(event["token"])
                    if len(events)==2:
                        proc.kill()
                        raise ConnectionResetError("test disconnect")
                return event
            with patch("theta_model.runtime.read",side_effect=disconnect):
                row=g.generate("a",4)
            self.assertEqual(row["tokens"],[4]*4)
            self.assertEqual(row["placement"]["action"],"recovered")
            self.assertNotEqual(old,g.digest)
            self.assertEqual(g.generate("a",2)["tokens"],[4]*2)


class Acceptance(unittest.TestCase):
    def test_relay_cost_uses_both_links_or_one_observation(self):
        from theta_model.optimizer import transfer
        a = dict(usb_bridge=True, network_ns=20, bytes_per_s=10**9, route="a")
        b = dict(a, network_ns=40, route="b")
        self.assertEqual(transfer([a,b],0,1,100,"decode"),230)
        a["links"] = {"1":dict(route=["a","b"], decode={"100":dict(wire=155)})}
        self.assertEqual(transfer([a,b],0,1,100,"decode"),155)

    def test_overlaps_and_unknowns(self):
        from theta_model.transport_metrics import coverage, compare
        self.assertEqual(coverage([(0,4),(2,8),(8,9)],100),0.09)
        self.assertIsNone(coverage(None,100))
        row=dict(model_hash="x",precision="fp32",context=32,input_ids=[3],
                 tokens=[4,4],generation_settings="greedy",single_request=True,
                 workers=["pc","android"],transport="tcp-mtls",stage_decode_ns=100,
                 decode_tps=10,exposed_waits_ns=[[2,12]],revision="a",route="usb")
        old=dict(row,transport="quic-mtls",decode_tps=5,revision="b")
        self.assertIsNone(compare(row,[dict(old,route="wifi")])["previous"])
        self.assertIsNone(compare(row,[dict(row,workers=["pc"])])["single"])
        result=compare(row,[old,dict(row,workers=["pc"]),dict(row,workers=["android"])])
        self.assertTrue(result["previous"]["passed"])
        self.assertFalse(result["single"]["passed"])
        self.assertFalse(result["communication"]["passed"])

    @unittest.skipUnless(hasattr(os,"splice"),"requires Linux splice")
    def test_relay_both_lanes_and_shutdown(self):
        import socket
        from contextlib import ExitStack
        from theta_model.usb import TetherRelay
        with ExitStack() as stack:
            server=stack.enter_context(socket.socket())
            server.bind(("127.0.0.4",0))
            server.listen()
            server.settimeout(3)
            port=server.getsockname()[1]
            relay=TetherRelay(("127.0.0.1","127.0.0.2"),("127.0.0.3","127.0.0.4"),port)
            stack.callback(relay.close)
            for payload in (b"data",b"control"):
                src=stack.enter_context(socket.create_connection(("127.0.0.1",port),
                    timeout=3,source_address=("127.0.0.2",0)))
                dst,address=server.accept()
                stack.enter_context(dst)
                self.assertEqual(address[0],"127.0.0.3")
                dst.settimeout(3)
                src.sendall(payload)
                self.assertEqual(dst.recv(64),payload)
                dst.sendall(b"ok")
                self.assertEqual(src.recv(64),b"ok")
            self.assertIsNone(relay.error)

    def test_private_android_bundles(self):
        import json
        import subprocess
        from theta_model.pair import prepare
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            fixture(path/"tiny.gguf",dim=32,ffn=64)
            args=options("run","--usb-tether","--prepare-pair",str(path/"pair"),
                         "--pair-ips","10.0.0.1,10.0.0.2","--context","32","--tokens","2",
                         "--prompt","a","--tensor","--tensor-sync","ffn")
            prepare(Path.cwd(),Path("/bin/true"),Model(path/"tiny.gguf"),args)
            for rank in range(2):
                stage=path/"pair"/str(rank)
                self.assertEqual(list(stage.glob("*.pem")),[stage/f"{rank}.pem"])
                self.assertEqual(stage.stat().st_mode & 0o077,0)
                plan=json.loads((stage/"plan.json").read_text())
                self.assertEqual(plan["usb_paths"],[["10.0.0.1","10.0.0.2"]])
                subprocess.run(["sh","-n",stage/"run.sh"],check=True)
