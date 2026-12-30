from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import patch

from tests.test_groups import options
from tests.test_native_model import fixture
from theta_model.apple import _rdma_ports, capabilities
from theta_model.gguf import Model
from theta_model.mac_rank import MacRank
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
