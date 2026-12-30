"""Run isolated Linux TCP groups and emit one JSON record per case."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import tempfile
import time


def credentials(root, count):
    def openssl(*args):
        return sp.check_output(["openssl", *args], cwd=root, stderr=sp.PIPE)

    # The model launcher also calls this on Macs with the system LibreSSL.
    (root / "ca.cnf").write_text(
        "[req]\ndistinguished_name=subject\nx509_extensions=ca\n"
        "[subject]\ncommonName=Theta\n[ca]\nbasicConstraints=critical,CA:TRUE\n"
    )
    openssl("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", "ca.key")
    openssl("req", "-x509", "-new", "-key", "ca.key", "-config", "ca.cnf",
            "-days", "1", "-subj", "/CN=Theta", "-out", "ca.pem")
    (root / "ext").write_text("subjectAltName=DNS:worker.infer\nextendedKeyUsage=clientAuth,serverAuth\n")
    pins = []
    for i in range(count):
        openssl("ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", "key")
        openssl("req", "-new", "-key", "key", "-subj", f"/CN=rank{i}", "-out", "csr")
        openssl("x509", "-req", "-in", "csr", "-CA", "ca.pem", "-CAkey", "ca.key",
                       "-days", "1", "-set_serial", str(i+1), "-extfile", "ext", "-out", "leaf")
        pins.append(hashlib.sha256(openssl("x509", "-in", "leaf", "-outform", "DER")).hexdigest())
        (root / f"{i}.pem").write_bytes(b"".join((root / p).read_bytes() for p in ("key", "leaf", "ca.pem")))
    return pins


def summarize(rows, warm, samples, error, started):
    measured = rows[warm:]
    times = sorted(row[1] for row in measured)
    success = len(times)
    # A failed setup or warm-up is separate from a timed round failure.
    failed = max(0, started - warm) - success
    if failed not in (0, 1) or success+failed > samples:
        raise ValueError("inconsistent attempted rounds")
    return dict(success=success, attempted=success+failed, failed=failed,
                skipped=samples-success-failed, error=error,
                latency_ns={f"p{p}": times[(success*p-1)//100] for p in (50, 95, 99)} if times else None,
                tcp_tx_bytes=sum(r[2] for r in measured), tcp_rx_bytes=sum(r[3] for r in measured))


def run(binary, root, op, size, count, warm, samples):
    pins = credentials(root, count)
    with socket.socket(type=socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    procs = []
    logs = []
    error = None
    try:
        for i in range(count):
            logs.append(open(root / f"log{i}", "w+"))
            procs.append(sp.Popen([binary, op, str(size), str(warm), str(samples), str(i),
                                   addr, root / f"{i}.pem", *pins], stdout=logs[i], stderr=logs[i]))
        deadline = time.monotonic() + 60 + (warm+samples)*2
        while any(p.poll() is None for p in procs):
            if any(p.returncode for p in procs) or time.monotonic() > deadline:
                error = "rank failure or timeout"
                break
            time.sleep(.01)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        for log in logs:
            log.close()
    started = 0
    rows, peaks, budgets = [], [], []
    for i, proc in enumerate(procs):
        lines = Path(logs[i].name).read_text().splitlines()
        if proc.returncode > 0:
            error = f"rank {i}: " + " ".join(lines[-3:])
        for line in lines:
            if line.startswith("begin "):
                started += 1
            if line.startswith("sample "):
                row = list(map(int, line.split()[1:]))
                if row[0] != len(rows) or i != 0:
                    raise ValueError("invalid round sequence")
                rows.append(row)
            if line.startswith("peak "):
                _, peak, budget = line.split()
                peaks.append(int(peak))
                budgets.append(int(budget))
    if len(rows) != samples+warm or len(peaks) != count:
        error = error or "incomplete group"
    return dict(operation=op, ranks=count, bytes=size, warmup=warm, requested=samples,
                payload_bytes_per_round=size*(count-1)*(2 if op == "allreduce" else 1),
                peak_rss_bytes=peaks, reserved_bytes=budgets, rounds=rows,
                **summarize(rows, warm, samples, error, started))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="use debug binary for smoke tests")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--sizes", nargs="+", type=int, default=[8192, 1048576])
    args = parser.parse_args()
    if not (0 < args.samples <= 100000 and 0 <= args.warmup <= 100000-args.samples
            and all(4 <= n <= 16 << 20 and n % 4 == 0 for n in args.sizes)):
        parser.error("invalid round count or F32 size")
    binary = Path(os.getenv("CARGO_TARGET_DIR", "target")) / ("debug" if args.debug else "release") / "examples/collective-bench"
    failed = False
    for size in args.sizes:
        for count in (2, 3, 5):
            for op in ("broadcast", "reduce", "allreduce"):
                with tempfile.TemporaryDirectory() as root:
                    result = run(binary, Path(root), op, size, count, args.warmup, args.samples)
                    print(json.dumps(result), flush=True)
                    failed |= bool(result["error"])
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
