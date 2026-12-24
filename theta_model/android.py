"""Provision the debug APK once. Request traffic then uses the pinned QUIC group."""

import json
import secrets
import shlex
import subprocess as sp
from pathlib import Path

from .gguf import check


def probe_result(data):
    # Maleoon writes driver diagnostics to stdout after the result.
    lines = [line for line in data.splitlines() if not line.startswith(b"<GPU> ")]
    check(len(lines) == 1, "Expected one stage probe result")
    return json.loads(lines[0])


class Application:
    def __init__(self, serial):
        self.adb = ["adb", "-s", serial, "shell", "-T"]
        self.name = secrets.token_hex(12)
        self.directory = "cache/stages/" + self.name
        self.limit = int(self.run("cat cache/stages/active").strip()) << 20
        check(32 << 20 <= self.limit <= 512 << 20, "Invalid Android session budget")
        path = sp.check_output(
            self.adb + ["pm path local.infer.worker"], text=True, timeout=15
        ).splitlines()[0]
        check(
            path.startswith("package:/") and path.endswith("/base.apk"),
            "Unsupported Android installation",
        )
        self.binary = str(Path(path[8:]).parent / "lib/arm64/libtheta_stage.so")

    def run(self, cmd, **kwargs):
        return sp.check_output(
            self.adb + ["run-as local.infer.worker sh -c " + shlex.quote("umask 077; " + cmd)],
            timeout=300,
            **kwargs,
        )

    def probe(self, backend, dim, kind):
        return probe_result(
            self.run(shlex.join([self.binary, "probe", backend, str(dim), str(kind)]))
        )

    def prepare(self, root, index):
        self.run("mkdir " + self.directory)
        try:
            for item in ["plan.json", f"{index}.bin", f"{index}.pem"]:
                with (root / item).open("rb") as f:
                    self.run(f"cat > {self.directory}/{item}", stdin=f)
        except BaseException:
            self.discard()
            raise

    def launch(self, index, digest, backend, budget):
        try:
            ticket = json.dumps(
                dict(rank=index, digest=digest, backend=backend, budget=budget)
            ).encode()
            self.run(
                f"cat > {self.directory}/job && mv {self.directory}/job {self.directory}.ready",
                input=ticket,
            )
        except BaseException:
            self.discard()
            raise

    def discard(self):
        # No cleanup via ADB is required after a normal exit. The service
        # removes its own directory even if USB has been disconnected.
        try:
            self.run(f"rm -rf {self.directory} {self.directory}.ready")
        except (OSError, sp.SubprocessError):
            pass
