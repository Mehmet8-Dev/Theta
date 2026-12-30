"""Lifecycle of an Apple stage on an explicitly authorized SSH host."""
import re
import secrets
import shlex
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import PurePosixPath

from .gguf import check

OPTIONS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]


@dataclass(frozen=True)
class MacRank:
    host: str
    stage: str

    def __post_init__(self):
        check(re.fullmatch(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9.-]*", self.host),
              "Expected a Mac SSH host or user@host")
        check(self.stage.startswith("/") and all(ord(c) >= 32 and c != "\x7f" for c in self.stage),
              "Provide an absolute path to the macOS stage")

    def command(self, *args):
        return ["ssh", "-T", *OPTIONS, self.host, shlex.join(args)]

    def probe(self, *args):
        from .apple import _run

        return _run(*self.command("/usr/bin/env", "LC_ALL=C", *args))

    def prepare(self, stack):
        identity = subprocess.check_output(
            self.command("uname", "-sm"), text=True, timeout=15).strip()
        check(identity == "Darwin arm64", f"{self.host} is not a native Apple Silicon Mac")
        tmp = PurePosixPath("/tmp") / ("theta-" + secrets.token_hex(16))
        subprocess.run(self.command("mkdir", "-m", "700", str(tmp)), check=True, timeout=15)
        stack.callback(self.cleanup, tmp)
        subprocess.run(self.command("test", "-x", self.stage), check=True, timeout=15)
        return tmp

    def cleanup(self, path):
        try:
            subprocess.run(self.command("rm", "-rf", str(path)), check=True, timeout=15)
        except (OSError, subprocess.SubprocessError) as error:
            warnings.warn(f"Could not clean private rank directory {path}: {error}")

    def upload(self, directory, paths):
        # The destination is generated locally from a fixed prefix and hex.
        # scp's default SFTP performs no shell expansion on file names.
        subprocess.run(
            ["scp", "-q", *OPTIONS, *map(str, paths), f"{self.host}:{directory}/"],
            check=True, timeout=600, stdin=subprocess.DEVNULL,
        )
