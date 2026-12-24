"""Distributed CPU generation, with local C3 staging and fresh authenticated QUIC links."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import tempfile
import time

# Import B7 credential generation without shadowing this script.
from importlib.util import module_from_spec, spec_from_file_location
spec = spec_from_file_location("collective_runner", Path(__file__).resolve().parents[2]/"collectives/run.py")
collectives = module_from_spec(spec)
spec.loader.exec_module(collectives)

BIN = Path(os.getenv("CARGO_TARGET_DIR", "target"))/"debug/examples"
PROFILES = {2: ["700000", "500000"], 3: ["800000:1", "500000:2", "500000:3"],
            4: ["600000", "400000", "400000", "400000"]}


def helper(*args):
    return sp.check_output([BIN/"c5", *args], timeout=30).decode()


def generate(root, model, ranks, prompt, count, sampling, victim=None):
    encoded = helper("encode", model, prompt).strip()
    pins = collectives.credentials(root, ranks)
    digest = hashlib.sha256((root/"manifest.pb").read_bytes()).hexdigest()
    with socket.socket(type=socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    jobs = []
    killed = False
    try:
        for rank in range(ranks):
            env = os.environ.copy()
            env.pop("THETA_C5_PAUSE", None)
            if rank == victim:
                env["THETA_C5_PAUSE"] = str(len(encoded.split(","))+2)
            command = [BIN/"c5", "rank", str(count), sampling, encoded, str(rank), root,
                       digest, str(10 << 20), addr, root/f"{rank}.pem", *pins]
            with (root/f"{rank}.log").open("wb") as log:
                jobs.append(sp.Popen(command, env=env, stdout=sp.PIPE, stderr=log))
        deadline = time.monotonic()+35
        while any(p.poll() is None for p in jobs):
            if time.monotonic() > deadline:
                raise TimeoutError("rank shutdown timeout")
            if victim is not None and not killed and "paused before ack" in (root/f"{victim}.log").read_text():
                jobs[victim].kill()
                killed = True
            time.sleep(.01)
        outputs = [p.communicate()[0].decode() for p in jobs]
        logs = [(root/f"{i}.log").read_text() for i in range(ranks)]
        if victim is not None:
            if not killed or jobs[victim].returncode != -9 or any(outputs):
                raise RuntimeError("fault not injected or partial output escaped")
            for i, p in enumerate(jobs):
                if i != victim and (p.returncode != 1 or "network released" not in logs[i]):
                    raise RuntimeError(logs[i])
            return {"ranks": ranks, "lost": victim, "partial_output": False, "survivors_released": True}
        if any(p.returncode for p in jobs) or len(set(outputs)) != 1:
            raise RuntimeError(f"failed rank or different results: {logs}")
    finally:
        for p in jobs:
            if p.poll() is None:
                p.kill()
            p.wait()
    stop, ids = outputs[0].rstrip("\n").split(" ", 1)
    text = helper("decode", model, encoded + (","+ids if ids else ""))
    return dict(ranks=ranks, sampling=sampling, stop=stop, generated=len(ids.split(",")) if ids else 0,
                ids=ids, text=text)


def check(root, model, ranks):
    cases = [("Once upon a time", 32, "greedy", "Limit"),
             ("Once", 16, "42:0.8", "Limit"),
             ("Once", 8, "196:1e8", "Eos"),
             ("x"*125, 8, "greedy", "Context"),
             ("Once", 0, "greedy", "Limit")]
    for prompt, count, sampling, reason in cases:
        actual = generate(root, model, ranks, prompt, count, sampling)
        expected = helper("reference", model, prompt, str(count), sampling)
        if actual["stop"] != reason or expected != f"{reason} {actual['ids']}\n{actual['text']}":
            raise ValueError((expected, actual))
        print(json.dumps(actual), flush=True)
    if ranks == 3:
        for victim in (0, 2):
            print(json.dumps(generate(root, model, ranks, "Once", 8, "greedy", victim)), flush=True)
        retry = generate(root, model, ranks, "Once", 16, "42:0.8")
        if helper("reference", model, "Once", "16", "42:0.8") != f"{retry['stop']} {retry['ids']}\n{retry['text']}":
            raise ValueError("restart mismatch")
        print(json.dumps(dict(retry, recovery=True)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--ranks", type=int, choices=PROFILES, default=2)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new", type=int, default=32)
    parser.add_argument("--sampling", default="greedy")
    args = parser.parse_args()
    sp.run(["cargo", "build", "--locked", "-p", "infer-model-manager", "-p", "infer-inference",
            "--example", "c3", "--example", "c5"], check=True)
    for ranks in (PROFILES if args.check else [args.ranks]):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sp.run([BIN/"c3", args.model, root, *PROFILES[ranks]], check=True, stdout=sys.stderr, timeout=30)
            if args.check:
                check(root, args.model, ranks)
            else:
                print(generate(root, args.model, ranks, args.prompt, args.max_new, args.sampling)["text"])


if __name__ == "__main__":
    main()
