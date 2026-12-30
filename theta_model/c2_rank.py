"""Provision fixed ranks through the C2 operator socket and enrolled workers."""

import json
import os
import re
import secrets
import shlex
import shutil
import socket
import stat
import subprocess as sp
import time
import warnings
from pathlib import Path, PurePosixPath

from .gguf import check
from .mac_rank import OPTIONS


def control(path, command):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(5)
        conn.connect(str(path))
        conn.sendall(command.encode())
        conn.shutdown(socket.SHUT_WR)
        with conn.makefile("rb") as response:
            return json.load(response)


# Run the same Unix socket exchange on the C2 operator host.
REMOTE_CONTROL = """import json, socket, sys
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
    conn.settimeout(5)
    conn.connect(sys.argv[1])
    conn.sendall(sys.argv[2].encode())
    conn.shutdown(socket.SHUT_WR)
    with conn.makefile("rb") as response:
        json.dump(json.load(response), sys.stdout)
"""
REMOTE_CREATE = """import os, stat, sys
from pathlib import Path
parent, directory = map(Path, sys.argv[1:])
parent.mkdir(mode=0o700, exist_ok=True)
info = parent.lstat()
if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
    raise SystemExit("C2 model-runs must be a private operator directory")
directory.mkdir(mode=0o700)
"""
BACKENDS = ("metal:0", "cuda:0", "vulkan:0", "vulkan:1", "cpu")
TERMINAL = {"Completed", "Failed", "Cancelled"}


class C2Ranks:
    def __init__(self, data, host, workers):
        check(1 <= len(workers) <= 3 and len(set(workers)) == len(workers)
              and all(re.fullmatch(r"[0-9a-f]{32}", w) and int(w, 16) for w in workers),
              "Use one to three distinct C2 worker IDs from the nodes command")
        self.workers = tuple(workers)
        if host:
            check(re.fullmatch(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9.-]*", host),
                  "Expected a C2 SSH host or user@host")
            data = PurePosixPath(data)
            check(data.is_absolute() and ".." not in data.parts
                  and all(ord(c) >= 32 and c != "\x7f" for c in str(data)),
                  "Use an absolute C2 data path on the operator host")
        else:
            data = Path(data).resolve()
        self.host, self.data = host, data
        self.run_id = secrets.token_hex(16)
        self.parent = data / "model-runs"
        self.directory = self.parent / self.run_id

    def ssh(self, *args):
        return ["ssh", "-T", *OPTIONS, self.host, shlex.join(map(str, args))]

    def request(self, *words):
        command = " ".join(map(str, words))
        path = self.data / "control.sock"
        if self.host:
            reply = json.loads(sp.check_output(
                self.ssh("python3", "-c", REMOTE_CONTROL, path, command), timeout=15))
        else:
            reply = control(path, command)
        check("error" not in reply, f"C2 rejected {words[0]} ({reply.get('error')})")
        return reply

    def inventory(self, *, rdma=False):
        nodes = {node["id"]: node for node in self.request("nodes")["nodes"]}
        inventory = {}
        for worker in self.workers:
            node = nodes.get(worker)
            check(node and node["state"] == "Ready" and "model-stage-v1" in node["backends"],
                  f"C2 worker {worker} is not ready for model stages")
            check(not rdma or "model-stage-rdma-v1" in node["backends"],
                  f"C2 worker {worker} does not advertise Thunderbolt RDMA")
            inventory[worker] = node
        return inventory

    @staticmethod
    def backend(node, requested):
        supported = [backend for backend in BACKENDS if backend in node["backends"]]
        check(supported, f"C2 worker {node['id']} has no model backend")
        if requested == "auto":
            return supported[0]
        requested = {"metal": "metal:0", "vulkan": "vulkan:0"}.get(requested, requested)
        check(requested in supported, f"C2 worker {node['id']} does not offer {requested}")
        return requested

    def stage(self, stack, root, digest, backends, profiles):
        if self.host:
            sp.run(self.ssh("python3", "-c", REMOTE_CREATE, self.parent, self.directory),
                   check=True, timeout=15)
        else:
            self.parent.mkdir(mode=0o700, exist_ok=True)
            info = self.parent.lstat()
            check(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
                  and not info.st_mode & 0o077, "C2 model-runs must be a private operator directory")
            self.directory.mkdir(mode=0o700)
        stack.callback(self.cleanup)
        for rank in range(1, len(self.workers) + 1):
            directory = self.directory / str(rank)
            paths = [root / "plan.json", root / f"{rank}.bin", root / f"{rank}.pem"]
            if self.host:
                sp.run(self.ssh("mkdir", "-m", "700", "--", directory), check=True, timeout=15)
                sp.run(["scp", "-q", *OPTIONS, *map(str, paths), f"{self.host}:{directory}/"],
                       check=True, timeout=600, stdin=sp.DEVNULL)
            else:
                directory.mkdir(mode=0o700)
                for path in paths:
                    target = directory / path.name
                    shutil.copyfile(path, target)
                    target.chmod(0o600)
        for rank, worker in enumerate(self.workers, 1):
            self.request("model-prepare", self.run_id, worker, rank, digest,
                         profiles[rank]["budget"], backends[rank])
        deadline = time.monotonic() + 600
        while True:
            states = {row["node"]: row["state"]
                      for row in self.request("model-status", self.run_id)["stages"]}
            check(states.keys() == set(self.workers)
                  and not any(state in ("Failed", "Cancelled") for state in states.values()),
                  f"C2 model staging failed ({states})")
            if all(state == "Prepared" for state in states.values()):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"C2 rank preparation timed out ({states})")
            time.sleep(0.25)
        self.request("model-start", self.run_id)

    def cleanup(self):
        try:
            rows = self.request("model-cancel", self.run_id)["stages"]
            deadline = time.monotonic() + 6
            while any(row["state"] not in TERMINAL for row in rows):
                if time.monotonic() >= deadline:
                    raise TimeoutError("C2 rank cancellation was not acknowledged")
                time.sleep(0.25)
                rows = self.request("model-status", self.run_id)["stages"]
        except (OSError, ValueError, sp.SubprocessError) as error:
            warnings.warn(f"Could not cancel C2 model run {self.run_id} ({error})")
        try:
            if self.host:
                sp.run(self.ssh("rm", "-rf", "--", self.directory), check=True, timeout=15)
            else:
                shutil.rmtree(self.directory)
        except (OSError, sp.SubprocessError) as error:
            warnings.warn(f"Could not remove C2 model run {self.run_id} ({error})")
