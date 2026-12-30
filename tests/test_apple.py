import hashlib
import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

from tests.test_groups import options
from tests.test_native_model import fixture
from theta_model.ane_bundle import accepted_bundle, package_digest, trace_digest, validate_metal4_bundle
from theta_model.apple import _rdma_ports, cable_edges, capabilities, rdma_status, tcp_route
from theta_model.gguf import Model
from theta_model.mac_rank import MacRank
from theta_model.placement import choose
from theta_model.runtime import Group


class AppleAdmission(unittest.TestCase):
    def test_metal4_bundle_requires_the_exported_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "0.mtlpackage"
            package.mkdir()
            data = package / "library"
            data.write_bytes(b"metal package")
            manifest = dict(version=2, engine="metal4", layers=[0],
                            packages={"0": package_digest(package)})
            (root / "manifest.json").write_text(json.dumps(manifest))
            validate_metal4_bundle(root)
            data.write_bytes(b"replaced package")
            with self.assertRaisesRegex(ValueError, "Metal 4 ML package digest mismatch"):
                validate_metal4_bundle(root)

    def test_ssh_host_key_verification_and_argument_boundaries(self):
        rank = MacRank("alice@studio.local", "/opt/Theta Rank/stage")
        argv = rank.command(rank.stage, "serve", "/tmp/name with spaces")
        self.assertIn("StrictHostKeyChecking=yes", argv)
        self.assertEqual(shlex.split(argv[-1]), [
            "/opt/Theta Rank/stage", "serve", "/tmp/name with spaces",
        ])
        for host in ("-oProxyCommand=cat", "localhost;whoami", "mac:/tmp", "a b"):
            with self.assertRaises(ValueError):
                MacRank(host, rank.stage)

    def test_rdma_requires_active_thunderbolt_port_and_valid_platform(self):
        self.assertEqual(_rdma_ports("""
hca_id: mlx5_1
  state: PORT_ACTIVE (4)
hca_id: rdma_en5
  state: PORT_DOWN (1)
hca_id: rdma_en6
  state: PORT_ACTIVE (4)
"""), [
            dict(name="rdma_en5", interface="en5", active=False),
            dict(name="rdma_en6", interface="en6", active=True),
        ])
        with patch("theta_model.apple.platform.system", return_value="Linux"):
            with patch("theta_model.apple._run") as execute:
                self.assertEqual(capabilities()["reason"], "requires_apple_silicon_macos")
                execute.assert_not_called()

    def test_control_route_and_verbs_port_are_independent(self):
        def mac(program, *_):
            return {
                "route": "interface: en0\ngateway: 192.0.2.1\n",
                "networksetup": "Hardware Port: Ethernet\nDevice: en0\n\n"
                                "Hardware Port: Thunderbolt Bridge\nDevice: bridge0\n",
                "sw_vers": "26.2\n",
                "ibv_devinfo": "hca_id: rdma_en2\n state: PORT_ACTIVE (4)\n"
                               "hca_id: rdma_en3\n state: PORT_DOWN (1)\n",
            }[program]

        self.assertEqual(tcp_route("192.0.2.2", mac)["kind"], "ethernet")
        self.assertEqual(rdma_status("rdma_en2", mac), "port_active")
        self.assertEqual(rdma_status("rdma_en3", mac), "port_inactive")
        self.assertEqual(rdma_status("rdma_en4", mac), "port_missing")
        self.assertEqual(rdma_status("rdma_en2", lambda *_: "26.1"), "macos_26_2_required")

    def test_bridge_route_requires_only_thunderbolt_member_ports(self):
        def route(members):
            return tcp_route("192.0.2.2", lambda cmd, *_: {
                "route": "interface: bridge0\n",
                "networksetup": "Hardware Port: Thunderbolt 1\nDevice: en2\n\n"
                                "Hardware Port: Ethernet\nDevice: en0\n",
                "ifconfig": "".join(f"\tmember: {interface} flags=3\n" for interface in members),
            }[cmd])

        self.assertEqual(route(["en2"])["kind"], "thunderbolt_ip")
        self.assertEqual(route(["en2", "en0"])["kind"], "mixed_bridge")
        self.assertEqual(route(["en0"])["kind"], "ethernet")

    def test_ane_evidence_rejects_a_replaced_package_or_instruments_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "1.mlpackage"
            package.mkdir()
            weights = package / "weights"
            weights.write_bytes(b"original")
            manifest = json.dumps(dict(version=2, layers=[1], packages={"1": package_digest(package)}))
            (root / "manifest.json").write_text(manifest)
            trace = root / "run.trace"
            trace.mkdir()
            sample = trace / "data"
            sample.write_bytes(b"original trace")
            evidence = root / "evidence.json"
            evidence.write_text(json.dumps(dict(
                bundle_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                hardware="Mac16,9", os_build="25C56", observed_device="ane",
                layers=[1], accuracy_passed=True, gain_passed=True,
                trace_file=trace.name, trace_sha256=trace_digest(trace),
            )))
            with patch("theta_model.apple._run", side_effect=lambda cmd, *_: {
                "sysctl": "Mac16,9", "sw_vers": "25C56",
            }[cmd]):
                accepted_bundle(root, evidence)
                sample.write_bytes(b"replaced trace")
                with self.assertRaisesRegex(ValueError, "Instruments trace digest mismatch"):
                    accepted_bundle(root, evidence)
                sample.write_bytes(b"original trace")
                weights.write_bytes(b"replacement")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    accepted_bundle(root, evidence)

    def test_rdma_topology_requires_each_physical_edge_and_exclusive_ports(self):
        star = ["1:rdma_en3,0:rdma_en1", "0:rdma_en2,2:rdma_en4", "0:rdma_en5,3:rdma_en6"]
        self.assertEqual(cable_edges(star, 4, ring=False)[0], ((0, "rdma_en1"), (1, "rdma_en3")))
        ring = ["0:rdma_en1,1:rdma_en3", "1:rdma_en5,2:rdma_en4",
                "2:rdma_en2,3:rdma_en6", "0:rdma_en2,3:rdma_en7"]
        self.assertEqual(len(cable_edges(ring, 4, ring=True)), 4)
        with self.assertRaisesRegex(ValueError, "Missing direct Thunderbolt edges"):
            cable_edges(ring[:-1], 4, ring=True)
        with self.assertRaisesRegex(ValueError, "duplicate RDMA cable or port"):
            cable_edges(ring[:-1] + ["0:rdma_en1,3:rdma_en7"], 4, ring=True)

    def test_rdma_pipeline_can_relay_between_workers_on_a_cable_star(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gguf = root / "fixture.gguf"
            fixture(gguf)
            args = options("run", "--mac", "studio-a.local", "--mac", "studio-b.local",
                           "--hub", "192.0.2.1", "--mac-ip", "192.0.2.2", "--mac-ip", "192.0.2.3",
                           "--mac-stage", "/opt/theta/model/stage", "--transport", "tb-rdma",
                           "--rdma-edge", "0:rdma_en1,1:rdma_en2", "--rdma-edge", "0:rdma_en3,2:rdma_en2")
            with (patch("theta_model.runtime.platform.system", return_value="Darwin"),
                  patch("theta_model.runtime.platform.machine", return_value="arm64")):
                group = Group(root, root / "stage", None, Model(gguf), args)
                self.assertEqual(group.rdma_edges, [
                    ((0, "rdma_en1"), (1, "rdma_en2")),
                    ((0, "rdma_en3"), (2, "rdma_en2")),
                ])
                args.mac_topology = "ring"
                with self.assertRaisesRegex(ValueError, r"Missing direct Thunderbolt edges: \[\(1, 2\)\]"):
                    Group(root, root / "stage", None, Model(gguf), args)

    def test_c2_rdma_keeps_fixed_rank_ports_and_requires_worker_capability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gguf = root / "fixture.gguf"
            fixture(gguf)
            worker = "01" * 16
            args = options("run", "--c2-worker", worker, "--hub", "192.0.2.1",
                           "--mac-ip", "192.0.2.2", "--transport", "tb-rdma",
                           "--rdma-port", "rdma_en1", "--rdma-port", "rdma_en2",
                           "--backends", "metal:0", "--rdma-direct", "--window", "1")
            with (patch("theta_model.runtime.platform.system", return_value="Darwin"),
                  patch("theta_model.runtime.platform.machine", return_value="arm64")):
                group = Group(root, root / "stage", None, Model(gguf), args)
            self.assertEqual(group.c2.workers, (worker,))
            self.assertEqual(group.rdma_ports, ["rdma_en1", "rdma_en2"])
            self.assertTrue(group.rdma_direct)
            node = dict(id=worker, state="Ready", backends=["metal:0", "model-stage-v1"])
            with patch.object(group.c2, "request", return_value={"nodes": [node]}):
                with self.assertRaisesRegex(ValueError, "does not advertise Thunderbolt RDMA"):
                    group.c2.inventory(rdma=True)
                node["backends"].append("model-stage-rdma-v1")
                self.assertEqual(group.c2.inventory(rdma=True)[worker], node)

    def test_mac_addresses_are_unique_and_rdma_is_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gguf = root / "fixture.gguf"
            fixture(gguf)
            common = ("run", "--mac", "studio.local", "--hub", "10.0.0.1",
                      "--mac-stage", "/opt/theta/stage")
            args = options(*common, "--mac-ip", "10.0.0.1")
            with self.assertRaisesRegex(ValueError, "distinct"):
                Group(root, root / "stage", None, Model(gguf), args)
            args = options(*common, "--rdma-port", "rdma_en2")
            with self.assertRaisesRegex(ValueError, "explicit"):
                Group(root, root / "stage", None, Model(gguf), args)
            args = options(*common, "--mac-ip", "10.0.0.2")
            group = Group(root, root / "stage", None, Model(gguf), args)
            self.assertEqual(group.n, 2)
            self.assertFalse(group.rdma_ports)

    def test_mac_placement_keeps_the_local_coordinator(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.gguf"
            fixture(path)
            model = Model(path)
            args = options("run", "--mac", "studio.local", "--optimize")
            profiles = [dict(gpu=False, ns=ns, network_ns=0, budget=1 << 30)
                        for ns in (1000, 1)]
            placement = choose(model, model.spec(args.context), profiles, args)
            self.assertTrue(all(row["workers"][0] == 0 for row in placement["candidates"]))
