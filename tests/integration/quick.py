"""C2 and two real workers. Replace just the SSH transport with an isolated shell."""
from pathlib import Path
import os
import subprocess as sp
import sys
import time
import runpy
from membership import wait_until

root = Path(os.environ["C2_DATA_DIR"])
peer = root / "peer"
peer.mkdir()
ssh = peer / "ssh"
ssh.write_text("""#!/bin/sh
set -eu
[ -z "${DATABASE_URL:-}${POSTGRES_PASSWORD:-}${C2_WEB_TOKEN:-}" ]
for arg do command=$arg; done
exec /bin/sh -c "$command"
""")
ssh.chmod(0o700)
env = dict(os.environ, HOME=str(peer), PATH=f"{peer}:{os.environ['PATH']}")
with sp.Popen(["./theta", "up", "127.0.0.1"]) as leader:
    try:
        for _ in range(160):
            assert leader.poll() is None
            if (root / "worker.pem").exists():
                break
            time.sleep(.2)
        wait_until(lambda s: sum(n["state"] == "Ready" for n in s["nodes"]) == 1)
        print("PASS local worker and C2", flush=True)
        cmd = [sys.executable, "-c", """import runpy,types
runpy.run_path('theta')['pc'](types.SimpleNamespace(host='test-pc',command='add'), '127.0.0.1')"""]
        with sp.Popen(cmd, env=env) as worker:
            try:
                state = wait_until(lambda s: sum(n["state"] == "Ready" for n in s["nodes"]) == 2)
                assert len({n["id"] for n in state["nodes"]}) == 2
                pem = peer / ".local/share/theta/worker.pem"
                assert pem.stat().st_mode & 0o777 == 0o600
                assert not (pem.parent / "ca.pem").exists()
                assert not list(root.glob("*.invite.*"))
                assert sp.run(["./theta", "nodes"], stdout=sp.DEVNULL).returncode == 0
                print("PASS PC tools, private enrollment, distinct identities, nodes", flush=True)
            finally:
                worker.terminate()
                worker.wait(timeout=6)
        launcher = runpy.run_path("theta")
        try:
            launcher["pair"]("127.0.0.1", ["false"])
            raise AssertionError("unexpected enrollment")
        except RuntimeError:
            assert not list(root.glob("*.invite.*"))
        print("PASS failed peer cleanup", flush=True)
        # A fake adb transports the invitation to a real TLS client via stdin.
        adb = peer / "adb"
        adb.write_text("""#!/bin/sh
set -eu
case "$3" in
  *'cat > cache/'*) cat > "$HOME/invite" ;;
  'am start '*)
    "$TEST_CLI" pair - "$HOME/usb.pem" < "$HOME/invite" 2>"$HOME/proof" >/dev/null &
    ;;
  *'rm -f cache/'*) rm -f "$HOME/invite" ;;
  *) exit 1 ;;
esac
""")
        adb.chmod(0o700)
        receiver = [sys.executable, "-u", "-c", """import runpy
runpy.run_path('theta')['usb_invite']('127.0.0.1', ['adb'])"""]
        env["TEST_CLI"] = str(launcher["CLI"])
        with sp.Popen(receiver, stdin=sp.PIPE, stdout=sp.PIPE, env=env, bufsize=0) as usb:
            deadline = time.monotonic() + 12
            try:
                assert "Katıl" in launcher["line"](usb.stdout, deadline)
                proof = launcher["line"](usb.stdout, deadline)
                assert proof.startswith("CSR SHA256 ") and proof == (peer / "proof").read_text().strip()
                usb.stdin.write((proof.split()[-1][:12] + "\n").encode())
                assert usb.wait(timeout=12) == 0
                assert not (peer / "invite").exists()
                assert (peer / "usb.pem").is_file()
            finally:
                if usb.poll() is None:
                    usb.kill()
        print("PASS USB transport simulation and TLS approval", flush=True)
        with launcher["child"]([launcher["C2"], "pair-qr", "127.0.0.1:18443"],
                                env=launcher["server_env"](),stdout=sp.PIPE,bufsize=0) as qr:
            deadline = time.monotonic() + 6
            assert "120 saniye" in launcher["line"](qr.stdout,deadline)
            row = launcher["line"](qr.stdout, deadline)
            assert row.startswith("\x1b[30;107m") and row.endswith("\x1b[0m")
            assert not list(root.glob("*.invite.*"))
        print("PASS terminal QR without invite files", flush=True)
    finally:
        leader.terminate()
        leader.wait(timeout=10)
