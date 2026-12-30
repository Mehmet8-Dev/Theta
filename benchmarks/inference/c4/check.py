"""Compare each process's ten residual boundaries with independent full CPU execution."""
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess as sp
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "collectives"))
from run import credentials

BIN = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "debug/examples"
LIMIT = 10 << 20


def compare(actual, expected, rows, rank):
    width = rows * 64
    size = 10 * width + (512 if rank == 0 else 0)
    if len(actual) != size * 4 or len(expected) != (10 * width + 512) * 4:
        raise ValueError(f"rank {rank}: wrong trace length")
    values = struct.unpack(f"<{size}f", actual)
    ref = struct.unpack_from(f"<{size}f", expected)
    maxima = []
    for phase in range(10 + int(rank == 0)):
        begin = phase * width
        end = min(size, begin + width) if phase < 10 else size
        errors = [abs(a-b) for a, b in zip(values[begin:end], ref[begin:end])]
        for i, delta in enumerate(errors):
            if not math.isfinite(delta) or delta > 1e-4 + 1e-5 * abs(ref[begin+i]):
                label = f"layer {phase//2} {('attention', 'mlp')[phase%2]}" if phase < 10 else "logits"
                token = i//64 if phase < 10 else rows-1
                raise ValueError(f"rank {rank} {label} token {token} index {i%64 if phase < 10 else i} max_abs={max(errors)}")
        maxima.append(max(errors))
    if rank == 0:
        def top5(y):
            return sorted(range(512), key=lambda i: -y[-512+i])[:5]
        if top5(values) != top5(ref):
            raise ValueError("top-5 mismatch")
    return maxima


def group(root, count, tokens, model):
    ids = ",".join(map(str, tokens))
    reference = sp.check_output([BIN/"c4", ids, "reference", model], timeout=30)
    pins = credentials(root, count)
    digest = hashlib.sha256((root/"manifest.pb").read_bytes()).hexdigest()
    with socket.socket(type=socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"

    def command(rank, limit=LIMIT):
        return [BIN/"c4", ids, str(rank), root, digest, str(limit), addr, root/f"{rank}.pem", *pins]

    def reject(args, reason):
        denied = sp.run(args, capture_output=True, timeout=5)
        if not denied.returncode or reason not in denied.stderr or denied.stdout:
            raise ValueError(f"expected {reason!r}, got {denied.stderr!r}")

    reject(command(0, 1), b"limit 1")
    if len(tokens) == 1:
        stale = command(1)
        stale[4] = "0"*64
        reject(stale, b"manifest digest mismatch")
        shard = next((root/"rank-1").iterdir())
        original = shard.read_bytes()
        try:
            shard.write_bytes(original[:-1])
            reject(command(1), b"bad shard")
        finally:
            shard.write_bytes(original)
    processes = []
    try:
        for i in range(count):
            with (root/f"{i}.trace").open("wb") as out:
                processes.append(sp.Popen(command(i), stdout=out))
        deadline = time.monotonic()+35
        while any(p.poll() is None for p in processes):
            if any(p.returncode for p in processes) or time.monotonic() > deadline:
                raise RuntimeError("rank failure or timeout")
            time.sleep(.01)
        if any(p.returncode for p in processes):
            raise RuntimeError("rank exited unsuccessfully")
    finally:
        for p in processes:
            if p.poll() is None:
                p.kill()
            p.wait()
    traces = [(root/f"{i}.trace").read_bytes() for i in range(count)]
    peaks = [compare(trace, reference, len(tokens), i) for i, trace in enumerate(traces)]
    if any(t != traces[0][:-2048] for t in traces[1:]):
        raise ValueError("rank residuals disagree")
    print(json.dumps(dict(ranks=count, tokens=len(tokens), reductions=10,
                          residual_max_abs=peaks[0][:10], logits_max_abs=peaks[0][-1])), flush=True)


def main(model):
    sp.run(["cargo", "build", "--locked", "-p", "infer-model-manager", "-p", "infer-inference",
            "--example", "c3", "--example", "c4"], check=True)
    for budgets in (["700000","500000"], ["800000:1","500000:2","500000:3"], ["600000","400000","400000","400000"]):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sp.run([BIN/"c3", model, root, *budgets], check=True, stdout=sys.stderr, timeout=30)
            for tokens in ([1], [1,260,300,400], [1,511,42,259,3,4,5,6], [1]+list(range(259,386))):
                group(root, len(budgets), tokens, model)


if __name__ == "__main__":
    main(sys.argv[1])
