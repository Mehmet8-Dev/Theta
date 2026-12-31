"""Theta model CLI."""

import json
import os
import subprocess as sp
from pathlib import Path

from .gguf import Model, check, quantize
from .runtime import Group


def configure(commands):
    sub = commands.add_parser("model", help="Theta GGUF motoru").add_subparsers(
        dest="op", required=True
    )
    apple = sub.add_parser("apple", help="Report Apple Silicon and Thunderbolt capabilities")
    apple.add_argument("--peer", metavar="IPV4", help="Inspect the route to a peer")
    apple.add_argument("--rdma-port", metavar="RDMA_EN", help="Explain readiness of this local Verbs port")
    apple.add_argument("--helper", type=Path, help="Path to the packaged theta-ane inventory helper")
    apple.add_argument("--trace-digest", type=Path, metavar="INSTRUMENTS_TRACE",
                       help="Print the content digest for an ANE acceptance trace")
    for command, help_text in (("prepare-ane", "Export a local Core ML bundle"),
                               ("prepare-metal4-ml", "Export a Metal 4 ML FFN bundle")):
        export = sub.add_parser(command, help=help_text)
        export.add_argument("path", type=Path)
        export.add_argument("output", type=Path)
        export.add_argument("--context", type=int, default=512)
        export.add_argument("--memory", type=int, default=2048, help="Standalone Metal stage budget in MiB")
        export.add_argument("--layer", action="append", type=int, required=True)
        if command == "prepare-ane":
            export.add_argument("--tensor-rank", type=int, choices=(0, 1),
                                help="Export the selected rank of a full TP2 FFN split")
            export.add_argument("--tensor-percent", type=int,
                                help="Match the full TP2 split used at run time")
            export.add_argument("--ffn-blocks", type=int,
                                help="Match the full TP2 FFN block split used at run time")
            export.add_argument("--full-layer", action="store_true",
                                help="Export a complete Llama layer with Core ML KV state")
            export.add_argument("--state-sequences", type=int, choices=range(1, 33), default=4,
                                metavar="N", help="Parallel sequence limit for full-layer state")
    for op in ("inspect", "quantize", "run", "serve"):
        p = sub.add_parser(op)
        p.add_argument("path", type=Path)
        p.add_argument("--context", type=int, default=512)
        if op == "quantize":
            p.add_argument("target", type=Path)
            p.add_argument("scheme", choices=["Q4_K_M", "Q8_0"])
        if op in ("run", "serve"):
            p.add_argument(
                "--groups", type=int, choices=range(1, 5), default=1,
                help="Partition ranks into independent model replicas",
            )
            p.add_argument("--ranks", type=int, default=1, help="same-host ranks")
            p.add_argument("--mac", action="append", default=[], metavar="SSH_HOST")
            p.add_argument("--transport", choices=("auto", "tcp", "tb-rdma"), default="auto",
                           help="tb-rdma opts in to unencrypted payloads on a trusted direct cable")
            p.add_argument("--rdma-direct", action="store_true",
                           help="Require common Verbs/Metal memory on the forward pipeline edge")
            p.add_argument("--rdma-tcp-recovery", action="store_true",
                           help="Rebuild a failed RDMA request from its confirmed prefix over mTLS TCP")
            p.add_argument("--rdma-port", action="append", default=[], metavar="RDMA_EN",
                           help="Thunderbolt Verbs port in rank order, including the coordinator")
            p.add_argument("--rdma-edge", action="append", default=[], metavar="RANK:PORT,RANK:PORT",
                           help="Physical cable for a three- or four-Mac RDMA group")
            p.add_argument("--mac-ip", action="append", default=[], metavar="IPV4",
                           help="Bind and verify a control/TCP address for each remote model rank")
            p.add_argument("--c2-worker", action="append", default=[], metavar="NODE_ID",
                           help="Launch a rank through an enrolled C2 worker (repeat in rank order)")
            p.add_argument("--c2-data", type=Path, metavar="PATH",
                           help="C2 data directory containing control.sock (defaults to local Theta C2 data)")
            p.add_argument("--c2-ssh", metavar="SSH_HOST",
                           help="Access the C2 operator host when its socket is remote")
            p.add_argument("--mac-stage", metavar="ABSOLUTE_PATH",
                           help="Installed Apple Silicon stage path on each Mac")
            p.add_argument("--mac-topology", choices=("star", "ring"), default="star",
                           help="Route pipeline activations through rank zero or through adjacent TCP ranks")
            p.add_argument("--android", action="append", default=[], metavar="SERIAL")
            p.add_argument(
                "--tensor", action="store_true", help="Distribute transformer projections over two ranks"
            )
            p.add_argument(
                "--tensor-sync", choices=("auto", "full", "ffn", "layers", "adaptive", "head"), default="auto",
                help="Select full tensor, FFN, contiguous layers, split vocabulary head, or adaptive placement",
            )
            p.add_argument(
                "--tensor-percent", type=int, help="Override first rank share in percent"
            )
            p.add_argument(
                "--android-only",
                action="store_true",
                help="Run all stages on Android. Set --hub to the first Android LAN IP",
            )
            p.add_argument(
                "--ffn-blocks",
                type=int,
                help="Override rank 0 FFN share in whole down-projection blocks per layer",
            )
            p.add_argument(
                "--activation", choices=("fp32", "auto", "fp16", "bf16", "int8", "int4", "q4"), default="fp32",
                help="Wire format. Auto chooses a bounded-error encoding per activation block",
            )
            p.add_argument("--usb-tether", action="store_true",
                           help="Require an active Linux to Android USB tether for TCP")
            p.add_argument("--hub", default="127.0.0.1")
            p.add_argument("--backends", default="cpu")
            p.add_argument("--ane-bundle", type=Path,
                           help="Use a locally exported Core ML bundle with one Metal stage")
            p.add_argument("--ane-tensor-bundles", nargs=2, type=Path, metavar=("RANK0", "RANK1"),
                           help="Use rank-specific Core ML FFNs for local Metal sequence parallelism")
            p.add_argument("--metal4-ml-bundle", type=Path,
                           help="Dispatch selected FFNs using the Metal 4 ML command encoder")
            p.add_argument("--ane", choices=("auto", "required", "off"),
                           help="Select Core ML using physically accepted evidence for this Mac")
            p.add_argument("--ane-evidence", type=Path,
                           help="Local physical ANE acceptance record for the exported bundle")
            p.add_argument("--memory", default="2048", help="MiB per stage, comma-separated")
            p.add_argument("--optimize",action="store_true",help="Rank feasible placements and re-evaluate between requests")
            p.add_argument("--pin-workers", type=lambda s: tuple(int(i) for i in s.split(",")),
                           help="Require exactly these inventory indices, in rank order (e.g. 0,2)")
            p.add_argument("--placement-history",type=Path,help="Store comparable decode observations locally")
            p.add_argument("--profile", type=Path)
            p.add_argument("--cost-table", type=Path, help="Local SQLite operator calibration")
            p.add_argument("--cost-phase", choices=("prefill","decode"), default="decode")
            p.add_argument("--cost-context", type=int, help="Target sequence length for placement")
            p.add_argument("--cost-rows", type=int, choices=(1,2,3,4), default=1)
            p.add_argument("--apk", action="store_true", help="Use active Android WorkerService")
            p.add_argument(
                "--relay", action="store_true", help="Route all activations through the hub"
            )
            p.add_argument("--hybrid", action="store_true")
            p.add_argument(
                "--speculate",
                action="store_true",
                help="Verify a prompt lookup draft during decode",
            )
            p.add_argument("--collective", choices=("direct", "ring", "recursive", "tree", "auto"), default="direct",
                           help="TCP tensor collective. Alternate algorithms require --window 1, and ring supports compact wire formats")
            p.add_argument("--sequence-parallel", action="store_true",
                           help="Shard prefill token rows across two tensor ranks")
            p.add_argument("--reduce-block", type=int, choices=(512, 1024, 2048, 4096, 8192))
            p.add_argument("--vocab-shards", choices=("rank0", "pc"))
            p.add_argument("--prefill-chunk", type=int, choices=(1, 2, 3, 4))
            p.add_argument(
                "--thermal", choices=("auto", "observe", "off"), default="off",
                help="Adapt at request boundaries, report only, or disable thermal sampling",
            )
            p.add_argument("--window", type=int, choices=(1, 2, 4), default=2)
            p.add_argument(
                "--pipeline-depth", type=int, choices=(1, 2, 3, 4),
                help="Maximum independent Vulkan pipeline windows in flight (1 disables overlap)",
            )
            if op == "run":
                p.add_argument(
                    "--also",
                    action="append",
                    default=[],
                    metavar="PROMPT",
                    help="Queue another prompt in the shared KV budget",
                )
                p.add_argument(
                    "--trace-position",
                    type=int,
                    help="Trace one zero-based position with --window 1",
                )
                p.add_argument("--profile-position",type=int,
                               help="Profile the actual window containing this position of sequence zero")
                p.add_argument("--prompt", default="Once upon a time")
                p.add_argument("--tokens", type=int, default=24)
                p.add_argument("--repeat", type=int, default=1)
                p.add_argument("--phase-split", metavar="PREFILL_RANKS,DECODE_RANKS",
                               help="Run separate on-host CPU phase groups with KV handoff")
                p.add_argument("--prefix-cache", action="store_true",
                               help="Reuse a private prompt prefix in the same standalone CPU run")
                p.add_argument("--transport-record", metavar="REVISION", help="Include comparable workload metadata in the result JSON")
                p.add_argument("--prepare-pair", type=Path, help="Prepare private, standalone Android USB stage directories")
                p.add_argument("--pair-ips", default="", help="Tether IPv4 addresses in rank order")
            else:
                p.add_argument(
                    "--continuous",
                    action="store_true",
                    help="Admit concurrent requests at decode boundaries",
                )
                p.add_argument("--port", type=int, default=18082)


def main(args, root, data, kit):
    if args.op == "apple":
        from .apple import capabilities

        if args.trace_digest:
            from .ane_bundle import trace_digest
            print(json.dumps(dict(trace_sha256=trace_digest(args.trace_digest))))
            return
        helper = args.helper
        if helper is None:
            packaged = root / "model" / "theta-ane"
            examples = (root / "bin" if kit else
                        Path(os.getenv("CARGO_TARGET_DIR", root / "target")) / "release") / "examples"
            candidate = packaged if packaged.is_file() else examples / "theta-ane"
            if candidate.is_file():
                helper = candidate
        print(json.dumps(capabilities(args.peer, rdma_port=args.rdma_port, helper=helper), indent=2))
        return
    model = Model(args.path)
    if args.op in ("prepare-ane", "prepare-metal4-ml"):
        from .ane_bundle import prepare

        print(prepare(model, args, metal4=args.op == "prepare-metal4-ml"))
        return
    if args.op == "inspect":
        print(
            json.dumps(
                dict(
                    spec=model.spec(args.context),
                    tensors=len(model.tensors),
                    types=sorted({t for _, t, _ in model.tensors.values()}),
                )
            )
        )
        return
    dist = (
        root / "bin"
        if kit
        else Path(os.getenv("CARGO_TARGET_DIR", root / "target")).resolve() / "release"
    )
    packaged = root / "model" / "stage"
    binary = packaged if packaged.is_file() else dist / "examples/stage"
    arm = (
        dist / "android/stage"
        if kit
        else dist.parent / "aarch64-linux-android/release/examples/stage"
    )
    if getattr(args,"transport_record",None) is not None:
        check(args.transport_record.strip() and not args.prepare_pair and args.groups == args.repeat == 1
              and not args.also and not args.speculate and args.trace_position is None
              and args.profile_position is None, "Transport record requires one untraced request")
    if getattr(args, "c2_worker", ()):
        check(args.groups == 1 and not getattr(args, "prepare_pair", None),
              "C2 requires one model group")
        if not (args.c2_data or args.c2_ssh):
            args.c2_data = data
    if getattr(args,"prepare_pair",None):
        check(not args.phase_split, "Phase split uses live local groups")
        check(args.collective == "direct" and not getattr(args, "prefix_cache", False),
              "Offline pair preparation uses the standard collective")
        from .pair import prepare
        return prepare(root,arm,model,args)
    if not kit and binary != packaged:
        sp.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--example",
                "stage",
                "-p",
                "infer-inference",
            ],
            cwd=root,
            check=True,
        )
    if args.op == "quantize":
        print(json.dumps(quantize(model, args.target, args.scheme, binary)))
        return
    check(not getattr(args, "prefix_cache", False) or args.groups == 1,
          "Prefix cache requires one private model group")
    if getattr(args, "phase_split", None):
        from .phases import run_phases
        return run_phases(root, binary, arm, model, args)
    if getattr(args, "groups", 1) > 1:
        from .groups import run_groups

        return run_groups(root, binary, arm, model, args, data)
    from .placement import session
    with session(root, binary, arm, model, args) as g:
        print(
            json.dumps(
                dict(
                    stages=g.ready, layers=g.plan["cuts"], ffn=g.plan["split"],
                    tensor_layout=g.plan["tensor_layout"], head_cut=g.plan["head_cut"], profiles=g.profiles, placement=g.placement
                )
            ),
            flush=True,
        )
        if args.op == "serve":
            from .server import serve

            serve(g, data, args.port)
        else:
            check(1 <= args.repeat <= 1000, "Expected 1–1000 requests")
            for _ in range(args.repeat):
                row = g.generate(args.prompt, args.tokens, [(p, args.tokens) for p in args.also])
                if getattr(args,"transport_record",None):
                    from .transport_metrics import record
                    row = record(g, row, args.transport_record)
                print(json.dumps(row, ensure_ascii=False), flush=True)
