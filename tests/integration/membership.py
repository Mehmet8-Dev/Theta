"""K04 against a local leader and two separately enrolled Linux processes."""
import json
import os
import subprocess as sp
import time
import socket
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


def exercise(server, addr, port, first, second, second_id, extra, extra_id):
    def stop(proc):
        proc.terminate()
        proc.wait(timeout=5)

    def launch(*args, **env):
        proc = sp.Popen(args, env=dict(os.environ, **env))
        stack.callback(stop, proc)
        return proc

    def ready(status):
        return (len([n for n in status["nodes"] if n["id"] != extra_id]) == 2
                and all(n["state"] == "Ready" for n in status["nodes"] if n["id"] != extra_id))

    with ExitStack() as stack:
        launch(server, C2_GRPC_ADDR=addr, C2_PORT=port)
        sock = Path(os.environ["C2_DATA_DIR"]) / "control.sock"
        for _ in range(80):
            if sock.exists():
                break
            time.sleep(.25)
        assert sock.exists()
        worker = server.parent / "worker-daemon"
        with socket.socket(type=socket.SOCK_DGRAM) as udp:
            udp.bind(("127.0.0.1",0))
            hub = f"127.0.0.1:{udp.getsockname()[1]}"
        launch(worker, addr, first, WORKER_QUIC_ADDR=hub)
        peer = launch(worker, addr, second)
        initial = wait_until(ready)
        assert all(n["threads"] > 0 and "cpu" in n["backends"] for n in initial["nodes"])
        plan = cli("plan", "8192")["plan"]
        assert len(plan["participants"]) == 2
        wait_until(lambda s: s["plan"]["state"] == "Prepared")
        cli("cancel", plan["id"])
        wait_until(lambda s: s["plan"]["state"] == "Cancelled")
        hub_id = next(n["id"] for n in initial["nodes"] if n["id"] != second_id)
        sp.run(["python3","-B","benchmarks/network/run.py",hub_id,hub,
                "--peers","1","--rounds","2"],check=True,timeout=65)
        run = cli("plan","16777216",hub_id,hub,"1000")["plan"]
        wait_until(lambda s: s["plan"]["state"] == "Prepared")
        cli("start",run["id"])
        cli("start",run["id"])
        time.sleep(3)
        cli("cancel",run["id"])
        cli("cancel",run["id"])
        wait_until(lambda s: s["plan"]["state"]=="Cancelled")
        launch(worker, addr, extra)
        wait_until(lambda s: sum(n["state"] == "Ready" for n in s["nodes"]) == 3)
        sp.run(["python3","-B","benchmarks/network/run.py",hub_id,hub,
                "--peers","2","--rounds","3","--bytes","8192"],check=True,timeout=50)
        # Revocation during transfer must stop the entire immutable group.
        run = cli("plan","16777216",hub_id,hub,"1000")["plan"]
        wait_until(lambda s: s["plan"]["state"] == "Prepared")
        cli("start",run["id"])
        time.sleep(3)
        sp.run([server, "revoke", extra_id], check=True)
        wait_until(lambda s: s["plan"]["state"]=="Failed" and
                   any(n["id"] == extra_id and n["state"] == "Revoked" for n in s["nodes"]))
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
        wait_until(lambda s: any(n["id"] == second_id and n["state"] == "Revoked" for n in s["nodes"]))
    print("K04: mTLS registration, prepare/cancel, expiry, re-registration and revocation passed")
