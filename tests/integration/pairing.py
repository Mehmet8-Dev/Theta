"""Run only against the disposable database created by c2-restart.sh."""
from pathlib import Path
import json
from membership import exercise
import os
import socket
import subprocess as sp
import tempfile
from contextlib import contextmanager

target = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "debug"
server = target / "c2-server"
client = target / "infer-cli"


def endpoint():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{s.getsockname()[1]}"


@contextmanager
def listen(operation):
    proc = sp.Popen([server, operation, endpoint()], stdin=sp.PIPE,
                    stdout=sp.PIPE, text=True)
    try:
        line = proc.stdout.readline()
        assert line.startswith("Invitation "), line
        invitation = Path(line.split()[1])
        assert invitation.with_suffix(".svg").is_file()
        assert invitation.stat().st_mode & 0o777 == 0o600
        yield proc, invitation
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


def approve(proc, invitation, output, previous=None):
    args = [client, "pair" if not previous else "renew", invitation, output]
    if previous:
        args.append(previous)
    code = json.loads(invitation.read_text())["code"]
    worker = sp.Popen(args, stderr=sp.PIPE, text=True)
    try:
        line = worker.stderr.readline()
        assert line.startswith("CSR SHA256 "), line
        assert proc.stdout.readline() == line
        stdout, _ = proc.communicate(line.split()[2][:12] + "\n", timeout=8)
        _, stderr = worker.communicate(timeout=8)
        assert worker.returncode == proc.returncode == 0, stderr
        assert code not in stdout + stderr and "PRIVATE KEY" not in stdout + stderr
        assert not invitation.exists()
        assert output.stat().st_mode & 0o777 == 0o600
        return stdout.split()[-1]
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()


def reject(invitation, old, output):
    result = sp.run([client, "renew", invitation, output, old],
                    capture_output=True, timeout=8)
    assert result.returncode != 0 and not output.exists()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        os.environ["C2_DATA_DIR"] = root
        first, second, bad = (Path(root) / f"{name}.pem" for name in ("first", "second", "bad"))
        with listen("pair") as (proc, invite):
            node = approve(proc, invite, first)
        with listen("renew") as (proc, invite):
            assert approve(proc, invite, second, first) == node
        peer = Path(root) / "peer.pem"
        with listen("pair") as (proc, invite):
            peer_id = approve(proc, invite, peer)
        extra = Path(root) / "extra.pem"
        with listen("pair") as (proc, invite):
            extra_id = approve(proc, invite, extra)
        exercise(server, endpoint(), endpoint().split(":")[1], second, peer, peer_id, extra, extra_id)
        with listen("renew") as (proc, invite):
            reject(invite, first, bad)
            sp.run([server, "revoke", node], check=True)
            reject(invite, second, bad)
    print("A3: TLS enrollment, mTLS renewal, rotation and revocation passed")
