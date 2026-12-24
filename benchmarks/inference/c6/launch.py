"""Prepare a private local CPU group, then launch C2."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c5"))
from run import BIN, PROFILES, collectives

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("--ranks", type=int, choices=PROFILES, default=2)
args = parser.parse_args()
if not os.getenv("C2_API_TOKEN"):
    parser.error("set C2_API_TOKEN")
os.umask(0o077)
# Never pass operator or database credentials to setup helpers.
env = {"PATH": os.environ["PATH"]}
binary = BIN.resolve()
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    subprocess.run([binary/"c3", args.model, root, *PROFILES[args.ranks]], env=env, check=True)
    saved = os.environ.copy()
    try:
        os.environ.clear()
        os.environ.update(env)
        pins = collectives.credentials(root, args.ranks)
    finally:
        os.environ.update(saved)
    for name in ("ca.key", "key"):
        (root/name).unlink()
    config = dict(model=str(args.model.resolve()), binary=str(binary/"c5"), cache=tmp,
                  digest=hashlib.sha256((root/"manifest.pb").read_bytes()).hexdigest(), pins=pins)
    os.environ["C2_API_ENGINE"] = json.dumps(config)
    import signal
    with subprocess.Popen([binary.parent/"c2-server"]) as server:
        def stop(*_):
            server.terminate()
        signal.signal(signal.SIGTERM, stop)
        try:
            sys.exit(server.wait())
        except KeyboardInterrupt:
            stop()
            server.wait()
