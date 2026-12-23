"""K04 against a local leader and two separately enrolled Linux processes."""
import json
import os
import subprocess as sp
import time
from contextlib import ExitStack
from pathlib import Path


def cli(*args):
    client = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "debug/infer-cli"
    return json.loads(sp.check_output([client, *args], timeout=5))


def wait_until(predicate, timeout=22):
    deadline = time.monotonic() + timeout
    current = None
    while time.monotonic() < deadline:
        try:
            current = cli("nodes")
            if predicate(current):
                return current
        except sp.CalledProcessError:
            pass
        time.sleep(.4)
    raise AssertionError(current)


def exercise(server, addr, port, first, second, second_id):
    def stop(proc):
        proc.terminate()
        proc.wait(timeout=5)

    def launch(*args, **env):
        proc = sp.Popen(args, env=dict(os.environ, **env))
        stack.callback(stop, proc)
        return proc

    def ready(status):
        return (len(status["nodes"]) == 2
                and all(n["state"] == "Ready" for n in status["nodes"]))

    with ExitStack() as stack:
        launch(server, C2_GRPC_ADDR=addr, C2_PORT=port)
        sock = Path(os.environ["C2_DATA_DIR"]) / "control.sock"
        for _ in range(80):
            if sock.exists():
                break
            time.sleep(.25)
        assert sock.exists()
        worker = server.parent / "worker-daemon"
        launch(worker, addr, first)
        peer = launch(worker, addr, second)
        initial = wait_until(ready)
        assert all(n["threads"] > 0 and "cpu" in n["backends"] for n in initial["nodes"])
        plan = cli("plan", "8192")["plan"]
        assert len(plan["participants"]) == 2
        wait_until(lambda s: s["plan"]["state"] == "Prepared")
        cli("cancel", plan["id"])
        wait_until(lambda s: s["plan"]["state"] == "Cancelled")
        stop(peer)
        wait_until(lambda s: any(n["state"] == "Offline" for n in s["nodes"]))
        assert sp.run([server.parent / "infer-cli", "plan", "8192"]).returncode != 0
        previous = launch(worker, addr, second)
        wait_until(ready)
        launch(worker, addr, second, WORKER_LIMIT_MIB="16")
        assert previous.wait(timeout=9) != 0, "old stream must terminate"
        wait_until(lambda s: ready(s) and any(n["id"] == second_id and
                   n["excluded"] == "insufficient memory" for n in s["nodes"]))
        sp.run([server, "revoke", second_id], check=True)
        wait_until(lambda s: any(n["state"] == "Revoked" for n in s["nodes"]))
    print("K04: mTLS registration, prepare/cancel, expiry, re-registration and revocation passed")
