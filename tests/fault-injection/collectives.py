"""Three enrolled Linux workers. Only run via c2-restart.sh --faults."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess as sp
import time

from membership import cli, wait_until
from pairing import approve, client, endpoint, listen, server


def launch(*args, **kwargs):
    proc = sp.Popen(args, **kwargs)
    stack.callback(proc.wait, timeout=5)
    stack.callback(proc.terminate)
    return proc


def worker(rank, stage=""):
    log = stack.enter_context(logs[rank].open("ab"))
    env = dict(os.environ, THETA_TEST_PAUSE=stage)
    if rank == 0:
        env["WORKER_QUIC_ADDR"] = hub
    return launch(server.parent / "worker-daemon", addr, keys[rank],
                  stderr=log, env=env)


def ready():
    wait_until(lambda s: sum(n["state"] == "Ready" for n in s["nodes"]) == 3)


def plan():
    p = cli("allreduce", nodes[0], hub, *nodes[1:])["plan"]
    assert p["participants"] == nodes and p["id"] not in failed
    return p["id"]


def start(run):
    wait_until(lambda s: s["plan"]["state"] == "Prepared")
    cli("start", run)


def rejected(run):
    r = sp.run([client, "start", run], capture_output=True, timeout=5)
    assert r.returncode and b'"error"' in r.stdout


def released(run, victim=None):
    for i, path in enumerate(logs):
        if i == victim:
            continue
        prefix = f"B6 released {list(bytes.fromhex(run))} "
        lines = [line for line in path.read_text().splitlines() if line.startswith(prefix)]
        assert len(lines) == 1, (run, i, lines)
        before, after, active = map(int, lines[0].removeprefix(prefix).split())
        assert before == after == (256 << 20) and active == 0, lines


with ExitStack() as stack:
    root = Path(os.environ["C2_DATA_DIR"])
    keys = [root / f"fault-{i}.pem" for i in range(3)]
    logs = [root / f"worker-{i}.log" for i in range(3)]
    nodes, failed = [], []
    addr, hub = endpoint(), endpoint()
    for key in keys:
        with listen("pair") as (proc, invite):
            nodes.append(approve(proc, invite, key))
    launch(server, env=dict(os.environ, C2_GRPC_ADDR=addr))
    deadline = time.monotonic() + 20
    while not (root / "control.sock").is_socket():
        assert time.monotonic() < deadline, "C2 control socket unavailable"
        time.sleep(.1)
    wait_until(lambda _: True)
    workers = [worker(0, "prepare"), worker(1), worker(2, "distribution")]
    for stage, victim, next_stage in [
        ("prepare", 0, "matmul"),
        ("matmul", 0, "reduce"),
        ("reduce", 0, ""),
        ("distribution", 2, ""),
    ]:
        ready()
        run = plan()
        if stage != "prepare":
            start(run)
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            if (f"B6 checkpoint {stage}" in logs[victim].read_text()
                    and all("B6 reserved" in path.read_text() for path in logs)):
                break
            time.sleep(.025)
        else:
            raise AssertionError(f"checkpoint missed: {stage}")
        workers[victim].kill()
        assert workers[victim].wait(timeout=5) == -9
        p = wait_until(lambda s: s["plan"]["state"] == "Failed", timeout=25)["plan"]
        assert p["id"] == run and p["failure"]["state"] == (
            "Preparing" if stage == "prepare" else "Running"), p
        assert p["graph"]["failure"] == p["failure"]
        assert p["graph"]["ranks"] == [None] * 3 and not p["elapsed_us"]
        released(run, victim)
        rejected(run)
        failed.append(run)
        print("B6", stage, run, "Failed", p["failure"], flush=True)
        workers[victim] = worker(victim, next_stage)
    ready()
    run = plan()
    for old in failed:
        rejected(old)
    start(run)
    p = wait_until(lambda s: s["plan"]["state"] == "Completed")["plan"]
    assert p["id"] == run and p["failure"] is None
    assert len({r["output_sha256"] for r in p["graph"]["ranks"]}) == 1
    released(run)
    print("B6 recovery", run, "Completed", flush=True)
