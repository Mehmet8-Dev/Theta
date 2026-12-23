#!/usr/bin/env python3
"""Drive a prepared C2 cluster over its local admin socket via infer-cli."""
import argparse
import ipaddress
import json
import math
import os
from pathlib import Path
import subprocess
import time


def cli(*args):
    binary = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "debug/infer-cli"
    return json.loads(subprocess.check_output([binary, *map(str, args)], timeout=5))


def wait(plan_id, state):
    deadline = time.monotonic()+65
    while time.monotonic() < deadline:
        plan = cli("nodes")["plan"]
        if not plan or plan["id"] != plan_id:
            raise RuntimeError("plan replaced")
        if plan["state"] == state:
            return plan
        if plan["state"] in ("Failed","Cancelled"):
            raise RuntimeError(plan["state"])
        time.sleep(.25)
    raise TimeoutError(state)


def run(node, address, peers, size, rounds):
    host = ipaddress.ip_address(address.rsplit(":",1)[0].strip("[]"))
    plan = cli("plan", size, node, address, rounds)["plan"]
    try:
        if len(plan["participants"]) != peers+1:
            raise ValueError("unexpected number of eligible workers")
        wait(plan["id"], "Prepared")
        cli("start", plan["id"])
        result = wait(plan["id"], "Completed")
    except BaseException:
        cli("cancel",plan["id"])
        raise
    samples = sorted(result["elapsed_us"])
    if len(samples)!=rounds:
        raise ValueError("incomplete measurements")
    result.update(transport="quic-mtls", network="loopback" if host.is_loopback else "non-loopback",
                  peers=peers, p50_us=samples[math.ceil(.5*rounds)-1],
                  p95_us=samples[math.ceil(.95*rounds)-1],verified=True)
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node",help="PC worker node ID")
    parser.add_argument("address",help="IP:UDP port, matching WORKER_QUIC_ADDR")
    parser.add_argument("--peers",required=True,type=int)
    parser.add_argument("--rounds",default=5,type=int)
    parser.add_argument("--bytes",type=int,nargs="+",default=[8192,16777216])
    args=parser.parse_args()
    for size in args.bytes:
        run(args.node,args.address,args.peers,size,args.rounds)
