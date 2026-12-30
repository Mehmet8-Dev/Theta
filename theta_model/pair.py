"""Prepare two private, one-day Android stage bundles for offline USB use."""
import hashlib
import ipaddress
import json
from pathlib import Path
import secrets
import shutil
import tempfile

from .gguf import check
from .plan import stage_files
from .runtime import credentials
from .tokens import Tokenizer


def prepare(root, arm, model, args):
    check(args.usb_tether and args.groups == 1 and not args.android and not args.apk
          and not args.relay and not args.hybrid and not args.also and args.repeat == 1,
          "Offline pair needs --usb-tether and a single prompt without ADB or relay")
    check(arm.is_file(), "Build the Android stage first")
    addresses = [ipaddress.IPv4Address(ip) for ip in args.pair_ips.split(",")]
    check(len(set(addresses)) == len(addresses) == 2
          and all(not (a.is_loopback or a.is_unspecified or a.is_multicast) for a in addresses),
          "Specify two distinct tether IPv4 addresses")
    ips = list(map(str, addresses))
    backends = args.backends.split(",")
    memory = [int(m) << 20 for m in args.memory.split(",")]
    for items in (backends, memory):
        if len(items) == 1:
            items *= 2
    check(len(backends) == len(memory) == 2 and all(b in ("cpu","vulkan","vulkan:0") for b in backends)
          and all(0 < m <= 1 << 40 for m in memory), "Specify two Android backends and budgets")
    spec = model.spec(args.context)
    ids = Tokenizer(model.meta).encode(args.prompt)
    check(0 < args.tokens and len(ids)+args.tokens <= spec["context"], "Request exceeds context")
    profiles = [dict(gpu=b!="cpu", budget=m, ns=1, network_ns=0) for b,m in zip(backends,memory)]
    dest = Path(args.prepare_pair).resolve()
    check(not dest.exists(), "Pair directory already exists")
    check(args.tensor_sync not in ("head","layers","adaptive") and args.vocab_shards is None
          and not args.pin_workers and not args.optimize and not args.profile and not args.cost_table,
          "Offline export requires explicit pipeline or tensor placement")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        pins = credentials(root,work,2)
        plan = stage_files(model,spec,profiles,False,work,pins,args.tensor,args.tensor_percent,
                           args.ffn_blocks,None,args.reduce_block,args.tensor_sync)
        plan.update(usb_paths=[ips], hub=f"{ips[0]}:{secrets.randbelow(14000)+49000}",
                    direct=False, activation=args.activation)
        raw = json.dumps(plan, separators=(",",":"),allow_nan=False).encode()
        digest = hashlib.sha256(raw).hexdigest()
        for rank in range(2):
            directory = work/"pair"/str(rank)
            directory.mkdir(mode=0o700,parents=True)
            (directory/"plan.json").write_bytes(raw)
            for ext in ("bin","pem"):
                (work/f"{rank}.{ext}").rename(directory/f"{rank}.{ext}")
            shutil.copyfile(arm, directory/"stage")
            (directory/"stage").chmod(0o700)
            if rank == 0:
                request = dict(epoch=1,window=1,scoped=True,input=ids,count=args.tokens)
                (directory/"request").write_text(json.dumps(request)+"\n")
            command = f"./stage serve . {rank} {digest} {backends[rank]} {memory[rank]}"
            if rank == 0:
                command += " < request"
            # The kernel-selected interface must be an active USB interface.
            script = f"""#!/system/bin/sh
set -eu
cd "$(dirname "$0")"
route=$(ip -4 route get {ips[1-rank]})
case " $route " in *" via "*) exit 2;; esac
case " $route " in *" src {ips[rank]} "*) ;; *) exit 2;; esac
dev=$(echo "$route" | awk '{{for(i=1;i<NF;i++) if($i=="dev") print $(i+1)}}')
case "$dev" in
  usb[0-9]*|rndis[0-9]*|ncm[0-9]*) ;;
  eth[0-9]*) case "$(readlink -f /sys/class/net/$dev/device/driver)" in
    */rndis_host|*/cdc_ncm|*/cdc_ether) ;; *) exit 2;; esac ;;
  *) exit 2;;
esac
exec {command}
"""
            (directory/"run.sh").write_text(script)
            (directory/"run.sh").chmod(0o700)
        (work/"pair").chmod(0o700)
        (work/"pair").rename(dest)
