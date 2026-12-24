"""Exercise the delivered tarball in a temporary HOME and disposable Compose project."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess as sp
import sys
import tempfile
import time
import urllib.request

archive = Path(sys.argv[1]).resolve()
model = Path(sys.argv[2]).resolve() if len(sys.argv)>2 else None
with tempfile.TemporaryDirectory(prefix="theta kit ") as tmp:
    sp.run(["tar", "-xzf", archive, "-C", tmp], check=True)
    os.chdir(Path(tmp) / "theta")
    env = dict(PATH=os.environ["PATH"], HOME=tmp, COMPOSE_PROJECT_NAME="theta-kit-" + secrets.token_hex(6))
    sockets = [socket.socket() for _ in range(5)]
    for sock, name in zip(sockets, ["PG_PORT", "ETCD_PORT", "C2_PORT", "C2_WEB_PORT", "C2_API_PORT"]):
        sock.bind(("127.0.0.1", 0))
        env[name] = str(sock.getsockname()[1])
    for sock in sockets:
        sock.close()
    entry = Path(tmp) / ".local/bin/theta"
    base = Path(tmp) / ".local/share/theta-c2"
    data = base / "var"

    def cli(*args, ok=True):
        result = sp.run([entry, *args], env=env, capture_output=True, timeout=60)
        assert (result.returncode == 0) == ok, (args, result.stdout[-800:], result.stderr[-500:])
        return result.stdout

    def sql(query):
        return sp.check_output(["docker", "compose", "-f", "infrastructure/docker/compose.yaml",
                                "exec", "-T", "postgres", "psql", "-U", "infer", "-d", "infer", "-Atc", query],
                               env=dict(env, POSTGRES_PASSWORD="unused")).strip()

    sp.run(["./theta", "install", "--ip", "127.0.0.1"], check=True, env=env)
    cli("doctor")
    with socket.socket() as busy:
        busy.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        busy.bind(("127.0.0.1", int(env["C2_PORT"])))
        busy.listen()
        assert b"ERR 127.0.0.1:" in cli("doctor", ok=False)
    before = entry.resolve()
    cli("update", archive, "--sha256", "0"*64, ok=False)
    assert entry.resolve() == before
    cli("update", archive, "--sha256", hashlib.sha256(archive.read_bytes()).hexdigest())
    assert entry.resolve() != before
    cli("update", "--rollback")
    assert entry.resolve() == before
    print("PASS install, doctor, checksum rejection, update and rollback", flush=True)
    previous = None
    try:
        for launch in range(2):
            extra = ["--model", model, "--backend", os.getenv("THETA_BACKEND","auto")] if model and launch==0 else []
            p = sp.Popen([entry, "up", *extra], env=env)
            try:
                for _ in range(200):
                    assert p.poll() is None
                    if (data / "worker.pem").is_file():
                        r = sp.run([entry, "nodes"], capture_output=True, env=env)
                        if r.returncode == 0:
                            snap = json.loads(r.stdout)
                            nodes = snap["nodes"]
                            if len(nodes) == 1 and nodes[0]["state"] == "Ready":
                                break
                    time.sleep(.25)
                else:
                    raise RuntimeError("worker timeout")
                assert b"Theta" in urllib.request.urlopen("http://127.0.0.1:" + env["C2_WEB_PORT"]).read()
                for f in ("worker.pem", "operator", "postgres-password", "ca.pem"):
                    assert (data / f).stat().st_mode & 0o777 == 0o600
                assert previous in (None, nodes[0]["id"])
                previous = nodes[0]["id"]
                if extra:
                    assert (data / "api-token").stat().st_mode & 0o777 == 0o600
                    url = "http://127.0.0.1:" + env["C2_API_PORT"] + "/v1/chat/completions"
                    req = urllib.request.Request(url, json.dumps({
                        "model":"stories260k","messages":[{"role":"user","content":"Once upon a time"}],
                        "max_tokens":12,"temperature":0
                    }).encode(), {"Content-Type":"application/json",
                                   "Authorization":"Bearer " + (data/"api-token").read_text().strip()})
                    with urllib.request.urlopen(req, timeout=40) as r:
                        assert json.load(r)["choices"][0]["message"]["content"].startswith(", there was a little girl")
                    print("PASS installed GPU API and separate key",flush=True)
                if launch == 0:
                    cli("backup")
                    saved, = (data / "backups").glob("*.tar.gz")
                    cli("restore", saved)
                    cli("restore", saved, "--apply", ok=False)
                else:
                    assert snap["epoch"] > 12
                print("PASS kit start", launch + 1, "and web, identity and file permissions", flush=True)
            finally:
                p.terminate()
                p.wait(timeout=10)
            if launch == 0:
                sql("UPDATE cluster_state SET epoch=12; UPDATE nodes SET revoked_at=now()")
                original = (data / "operator").read_bytes()
                (data / "operator").write_bytes(b"replacement")
                cli("restore", saved, "--apply")
                assert (data / "operator").read_bytes() == original
                assert sql("SELECT count(*) FROM nodes WHERE revoked_at IS NULL") == b"1"
                assert len(list((data / "backups").glob("*.tar.gz"))) == 2
                print("PASS live backup, restore guard, safety copy and transactional recovery", flush=True)
            cli("deps-stop")
    finally:
        sp.run(["docker", "compose", "-f", "infrastructure/docker/compose.yaml", "down", "--volumes"],
               env=dict(env, POSTGRES_PASSWORD="unused"), check=True)
