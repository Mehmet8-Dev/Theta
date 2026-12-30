import hashlib
import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

from tests.test_groups import options
from tests.test_native_model import fixture
from theta_model.ane_bundle import accepted_bundle, package_digest
from theta_model.apple import _rdma_ports, cable_edges, capabilities, rdma_status, tcp_route
from theta_model.gguf import Model
from theta_model.mac_rank import MacRank
from theta_model.placement import choose
from theta_model.runtime import Group


class AppleAdmission(unittest.TestCase):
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

    def test_ane_evidence_rejects_a_replaced_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "1.mlpackage"
            package.mkdir()
            weights = package / "weights"
            weights.write_bytes(b"original")
            manifest = json.dumps(dict(version=2, layers=[1], packages={"1": package_digest(package)}))
            (root / "manifest.json").write_text(manifest)
            evidence = root / "evidence.json"
            evidence.write_text(json.dumps(dict(
                bundle_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                hardware="Mac16,9", os_build="25C56", observed_device="ane",
                layers=[1], accuracy_passed=True, gain_passed=True,
            )))
            with patch("theta_model.apple._run", side_effect=lambda cmd, *_: {
                "sysctl": "Mac16,9", "sw_vers": "25C56",
            }[cmd]):
                accepted_bundle(root, evidence)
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
