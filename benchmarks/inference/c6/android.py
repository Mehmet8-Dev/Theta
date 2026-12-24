"""Opt-in Android ranks. Only the selected shard and a run-specific identity leave the PC."""
from contextlib import contextmanager
from pathlib import Path
import secrets
import shutil
import subprocess as sp
import sys


@contextmanager
def stage(serial, rank, cache, executable, env):
    adb = shutil.which("adb")
    if not adb or not executable.is_file():
        raise RuntimeError("ADB and an Android ARM64 build of example c5 are required")

    def run(*args, timeout=60):
        return sp.check_output([adb, "-s", serial, *args], env=env, timeout=timeout, text=True).strip()

    if run("shell", "getprop", "ro.product.cpu.abi") != "arm64-v8a":
        raise RuntimeError("Expected an authorized Android ARM64 target")
    path = f"/data/local/tmp/theta-{secrets.token_hex(12)}"
    run("shell", "mkdir", "-m", "700", path)
    try:
        run("push", executable, cache/"manifest.pb", cache/f"rank-{rank}",
            cache/f"{rank}.pem", path+"/")
        run("shell", "chmod", "700", path+"/c5")
        yield dict(adb=str(Path(adb).resolve()), serial=serial, directory=path)
    finally:
        try:
            run("shell", "rm", "-r", path, timeout=5)
        except (OSError, sp.SubprocessError):
            print(f"Android cleanup not confirmed for rank {rank} at {path}", file=sys.stderr)
