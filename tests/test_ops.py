import io
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "theta"))
ops = cli["ops"]


class Operations(unittest.TestCase):
    def test_backend_option_for_remote_process(self):
        for name in ("cuda:0","auto","cpu","vulkan:1"):
            self.assertEqual(ops.backend(name),name)
            self.assertIn(f"Environment=THETA_BACKEND={name}\n", ops.unit("/bin/true","","test",name))
        for name in ("cuda:-1","cpu;echo","auto\nExecStart=x","vulkan:65536"):
            with self.assertRaises(ValueError):
                ops.backend(name)

    def test_batch_usb(self):
        devices = """List of devices attached
one device usb:1
two unauthorized usb:2
three offline usb:3
four device usb:4
one device usb:1
192.0.2.20:5555 device product:test
"""
        with patch.object(sys, "stdout"), patch.object(sys, "stdin"), patch.object(sys, "stderr"), \
             patch.object(ops.sp, "check_output", return_value=devices), \
             patch.dict(cli["android"].__globals__) as env:
            calls = []

            def pair(args, ip, adb):
                calls.append(adb)
                if adb[-1] == "one":
                    raise RuntimeError("offline")

            env["android_one"] = pair
            with self.assertRaisesRegex(RuntimeError, "one"):
                cli["android"](SimpleNamespace(all=True, serial=None), "192.0.2.1")
            self.assertEqual(calls, [["adb", "-s", "one"], ["adb", "-s", "four"]])
            calls.clear()
            cli["android"](SimpleNamespace(all=False, serial=["B", "B", "A"]), "192.0.2.1")
            self.assertEqual([a[-1] for a in calls], ["B", "A"])

    def test_unit_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ops, "UNITS", Path(tmp)), \
             patch.object(ops, "ENTRY", Path(__file__)), patch.object(ops, "run") as run:
            ops.service(SimpleNamespace(action="enable"))
            ops.schedule("enable")
            self.assertIn("Restart=on-failure", (Path(tmp) / "theta.service").read_text())
            self.assertIn("Persistent=true", (Path(tmp) / "theta-backup.timer").read_text())
            self.assertIn("/theta backup", (Path(tmp) / "theta-backup.service").read_text())
            run.assert_any_call("systemctl", "--user", "enable", "--now", "theta.service")
            run.assert_any_call("systemctl", "--user", "enable", "--now", "theta-backup.timer")
        with patch.object(ops.sp, "run") as run:
            cli["remote_service"](["ssh", "pc"], "192.0.2.2")
            self.assertIn(b"192.0.2.2:18444", run.call_args.kwargs["input"])
            self.assertIn("restart theta-worker.service", run.call_args.args[0][-1])

    def test_invalid_archive(self):
        for name in ("theta/../outside", "/outside", "theta/link"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "test.tar.gz"
                with tarfile.open(path, "w:gz") as archive:
                    item = tarfile.TarInfo(name)
                    if name.endswith("link"):
                        item.type = tarfile.SYMTYPE
                        item.linkname = ".."
                    archive.addfile(item, io.BytesIO())
                with self.assertRaises(RuntimeError):
                    ops.unpack(path, Path(tmp))
