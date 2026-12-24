"""Prepare a private local compute group, then launch C2."""
from contextlib import ExitStack
from ipaddress import IPv4Address
import argparse
import android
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
parser.add_argument("--ranks", type=int, choices=PROFILES)
parser.add_argument("--backend", default=os.getenv("THETA_BACKEND", "auto"),
                    help="cpu, cuda:0, vulkan:0, auto or comma-separated rank choices")
parser.add_argument("--android", action="append", default=[], metavar="SERIAL",
                    help="one authorized ADB device per additional rank")
parser.add_argument("--hub", type=IPv4Address, help="PC LAN IPv4 address for QUIC only")
args = parser.parse_args()
args.ranks = args.ranks or max(2, 1 + len(args.android))
if args.android:
    if len(set(args.android)) != len(args.android) or len(args.android) != args.ranks - 1 or args.ranks > 4:
        parser.error("select one to three distinct phones plus the local rank")
    if not args.hub or args.hub.is_unspecified or args.hub.is_multicast or args.hub.is_reserved:
        parser.error("set --hub to the PC LAN address")
elif args.hub:
    parser.error("--hub requires --android")
if len(args.backend.split(",")) not in (1, args.ranks):
    parser.error("expected a single backend or one per rank")
os.environ["THETA_BACKEND"] = args.backend
if not os.getenv("C2_API_TOKEN"):
    parser.error("set C2_API_TOKEN")
os.umask(0o077)
# Never pass operator or database credentials to setup helpers.
env = {"PATH": os.environ["PATH"]}
kit = Path(__file__).resolve().parents[3]/"bin"
binary = kit/"examples" if (kit/"c2-server").is_file() else BIN.resolve()
with tempfile.TemporaryDirectory() as tmp, ExitStack() as devices:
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
    if args.android:
        arm = (kit/"android/c5" if binary.parent == kit else
               binary.parents[1]/"aarch64-linux-android/release/examples/c5")
        config["hub"] = str(args.hub)
        config["phones"] = [devices.enter_context(android.stage(serial, i, root, arm, env))
                            for i, serial in enumerate(args.android, 1)]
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
