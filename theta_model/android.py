"""Provision the debug APK once. Request traffic then uses the pinned TCP group."""

import json
import secrets
import shlex
import subprocess as sp
from pathlib import Path

from .gguf import check, stride


def probe_result(data):
    # Maleoon writes driver diagnostics to stdout after the result.
    lines = [line for line in data.splitlines() if not line.startswith(b"<GPU> ")]
    check(len(lines) == 1, "Expected one stage probe result")
    return json.loads(lines[0])


def session_limit(raw):
    version, _, value = raw.strip().partition(b":")
    check(version == b"v2" and value.isdigit(), "Update Android worker for shared memory budgets")
    mib = int(value)
    check(32 <= mib <= 2**31 - 1, "Android worker busy or insufficient free memory")
    return mib << 20


def model_allocation(plan, rank, gpu, budget):
    """APK pipeline ranks exclude embeddings and the vocabulary projection."""
    spec = plan["spec"]
    dim = spec["dim"]
    layers = plan["cuts"][rank + 1] - plan["cuts"][rank]
    kv = 8 * spec["context"] * (dim // spec["heads"]) * spec["kv"] * layers
    weights = peak = 0
    for matrix in plan["weights"][rank]:
        kind, rows, cols = (matrix[key] for key in ("kind", "rows", "cols"))
        raw = stride(kind, cols) * rows
        dense = 4 * rows * cols
        size = dense if gpu and rows > 1 and kind not in (6, 8, 12, 14) else raw
        weights += max(size, dense) if rows == 1 else size
        # Temporary packed input and a staging copy can coexist during upload.
        peak = max(peak, raw + size if gpu else raw)
    activation = 4 * (8 * dim + 4 * spec["ffn"] + spec["context"])
    # Keep runtime and TCP overhead separate from KV and resident weights.
    readback = 4 * 65536 * 4 if gpu else 0
    # Page ownership, generations and free lists are separate from KV payload.
    page_metadata = spec["context"] * layers * 64
    if gpu:
        # Up to 32 admitted sequences, one table per layer and four dispatch rows.
        page_metadata += (32 * layers + 4) * (32 + 2048 * 4)
    # Up to four windows of four reusable host rows on a Vulkan pipeline.
    pipeline_rows = 12 * dim * 4 if gpu and len(plan["cuts"]) > 2 else 0
    workspace = (16 << 20) + max(peak, 4 * activation + readback + page_metadata + pipeline_rows)
    direction = (2 << 20) + dim * 4 * 2
    allocation = {
        "weights": weights,
        "kv": kv,
        "workspace": workspace,
        "tx": direction,
        "rx": direction,
    }
    check(sum(allocation.values()) <= budget, f"Android rank {rank} exceeds shared memory budget")
    return allocation


class Application:
    def __init__(self, serial):
        self.adb = ["adb", "-s", serial, "shell", "-T"]
        self.name = secrets.token_hex(12)
        self.directory = "cache/stages/" + self.name
        self.limit = session_limit(self.run("cat cache/stages/active"))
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

    def stage_digest(self):
        value = self.run(shlex.join(["sha256sum", self.binary])).split()[0].decode("ascii")
        check(len(value) == 64 and all(c in "0123456789abcdef" for c in value),
              "Invalid installed stage digest")
        return value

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

    def launch(self, index, digest, backend, allocation, thermal=False):
        try:
            ticket = json.dumps(
                dict(
                    version=3,
                    thermal=thermal,
                    rank=index,
                    digest=digest,
                    backend=backend,
                    allocation=allocation,
                    budget=allocation["weights"] + allocation["kv"],
                )
            ).encode()
            self.run(
                f"cat > {self.directory}/job && mv {self.directory}/job {self.directory}.ready",
                input=ticket,
            )
            # Read one atomically published admission response before opening the hub.
            reply = self.directory + ".reply"
            result = self.run(
                f"i=0; while [ ! -f {reply} ] && [ $i -lt 100 ]; do "
                f"sleep 0.1; i=$((i+1)); done; cat {reply}; rm -f {reply}"
            ).strip()
            check(result != b"budget", "Android memory pressure or shared budget exhausted")
            check(result == b"accepted", "Android stage launch refused or timed out")
        except BaseException:
            self.discard()
            raise

    def discard(self):
        # No cleanup via ADB is required after a normal exit. The service
        # removes its own directory even if USB has been disconnected.
        try:
            self.run(f"rm -rf {self.directory} {self.directory}.ready {self.directory}.reply")
        except (OSError, sp.SubprocessError):
            pass
