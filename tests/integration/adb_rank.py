#!/usr/bin/python3
"""Isolated ADB stand-in. Exercise staging and QUIC with real Linux rank processes."""
import os
from pathlib import Path
import shutil
import sys

assert len(sys.argv) > 4 and sys.argv[1] == "-s" and sys.argv[2] in ("test1", "test2")
assert not {"DATABASE_URL", "C2_API_TOKEN", "POSTGRES_PASSWORD", "C2_WEB_TOKEN"} & os.environ.keys()
root = Path(__file__).parent / sys.argv[2]


def local(value):
    if not value.startswith("/data/local/tmp/"):
        return value
    path = root / value.removeprefix("/data/local/tmp/")
    assert path.resolve().is_relative_to(root.resolve())
    return str(path)


args = sys.argv[3:]
if args[0] == "push":
    dest = Path(local(args[-1]))
    rank = sys.argv[2][-1]
    assert sorted(Path(f).name for f in args[1:-1]) == [rank+".pem", "c5", "manifest.pb", "rank-"+rank]
    for file in map(Path, args[1:-1]):
        if file.is_dir():
            shutil.copytree(file, dest/file.name)
        else:
            shutil.copy2(file, dest/file.name)
elif args[0] == "shell":
    cmd = args[1:]
    if cmd == ["getprop", "ro.product.cpu.abi"]:
        print("arm64-v8a")
    elif cmd[:3] == ["mkdir", "-m", "700"]:
        Path(local(cmd[-1])).mkdir(mode=0o700)
    elif cmd[:2] == ["chmod", "700"]:
        Path(local(cmd[-1])).chmod(0o700)
    elif cmd[:2] == ["rm", "-r"]:
        shutil.rmtree(local(cmd[-1]))
    elif cmd[:3] == ["-T", "exec", "env"]:
        assert cmd[3].startswith("THETA_BACKEND=")
        binary, *params = map(local, cmd[4:])
        os.execve(binary, [binary, *params], {"THETA_BACKEND": cmd[3].split("=")[1]})
    else:
        raise ValueError(cmd)
else:
    raise ValueError(args)
