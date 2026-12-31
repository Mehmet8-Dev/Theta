"""Export static FFN subgraphs from staged Metal rank weights."""
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

from .gguf import check, stride
from .plan import stage_files


def package_digest(path):
    check(path.is_dir() and not path.is_symlink(), "Missing Core ML package")
    return _directory_digest(path)


def _directory_digest(path):
    digest = hashlib.sha256()
    files = 0
    for entry in sorted(path.rglob("*")):
        check(not entry.is_symlink(), f"{path.name} contains a symbolic link")
        if entry.is_file():
            with entry.open("rb") as source:
                digest.update(entry.relative_to(path).as_posix().encode() + b"\0")
                digest.update(hashlib.file_digest(source, "sha256").digest())
            files += 1
    check(files > 0, f"{path.name} has no files")
    return digest.hexdigest()


def trace_digest(path):
    check(path.suffix == ".trace" and not path.is_symlink(), "Expected a local Instruments .trace")
    if path.is_dir():
        return _directory_digest(path)
    check(path.is_file() and path.stat().st_size > 0, "Missing Instruments trace data")
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def accepted_bundle(bundle, evidence):
    from .apple import _run

    check(bundle is not None and evidence is not None, "ANE bundle and physical evidence required")
    trace = json.loads(evidence.read_text())
    manifest = (bundle / "manifest.json").read_bytes()
    contract = json.loads(manifest)
    check(isinstance(trace, dict) and isinstance(contract, dict), "ANE acceptance requires JSON objects")
    hardware = (_run("sysctl", "-n", "hw.model") or "").strip()
    build = (_run("sw_vers", "-buildVersion") or "").strip()
    check(contract.get("version") in (2, 3) and hardware and build
          and trace.get("bundle_sha256") == hashlib.sha256(manifest).hexdigest()
          and trace.get("hardware") == hardware and trace.get("os_build") == build
          and trace.get("observed_device") == "ane"
          and trace.get("layers") == contract.get("layers")
          and trace.get("accuracy_passed") is True and trace.get("gain_passed") is True,
          "ANE evidence does not cover this bundle, hardware, OS build and acceptance criteria")
    filename = trace.get("trace_file")
    check(isinstance(filename, str) and filename and not Path(filename).is_absolute(),
          "ANE evidence requires a relative Instruments trace path")
    trace_path = evidence.parent / filename
    check(trace_path.resolve().is_relative_to(evidence.parent.resolve()),
          "Keep the Instruments trace inside the acceptance record directory")
    check(trace_digest(trace_path) == trace.get("trace_sha256"), "Instruments trace digest mismatch")
    check(all(package_digest(bundle / f"{layer}.mlpackage") == contract["packages"][str(layer)]
              for layer in contract["layers"]), "Core ML package digest mismatch")


def validate_metal4_bundle(bundle):
    contract = json.loads((bundle / "manifest.json").read_text())
    check(isinstance(contract, dict) and contract.get("engine") == "metal4"
          and contract.get("version") == 2, "Expected a Metal 4 ML bundle")
    layers = contract.get("layers")
    packages = contract.get("packages")
    check(isinstance(layers, list) and layers
          and all(type(layer) is int and 0 <= layer < 256 for layer in layers)
          and layers == sorted(set(layers)) and isinstance(packages, dict),
          "Invalid Metal 4 ML bundle layers")
    check(all(package_digest(bundle / f"{layer}.mtlpackage") == packages.get(str(layer))
              for layer in layers), "Metal 4 ML package digest mismatch")


def _convert_tensor_ffn(ct, np, gate, up, down):
    from coremltools.converters.mil.mil import Builder as mb, types

    with np.errstate(over="ignore"):
        gate, up, down = (matrix.astype(np.float16) for matrix in (gate, up, down))
    check(all(np.isfinite(matrix).all() for matrix in (gate, up, down)),
          "ANE FFN weight exceeds FP16 storage")

    @mb.program(input_specs=[mb.TensorSpec((1, gate.shape[1]), dtype=types.fp32)],
                opset_version=ct.target.iOS18)
    def program(hidden):
        x = mb.cast(x=hidden, dtype="fp16")
        gated = mb.silu(x=mb.linear(x=x, weight=gate))
        fused = mb.mul(x=gated, y=mb.linear(x=x, weight=up))
        return mb.cast(x=mb.linear(x=fused, weight=down), dtype="fp32", name="result")

    return ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16)


def prepare(model, args, *, metal4=False):
    check(platform.system() == "Darwin" and platform.machine() == "arm64",
          "Core ML export requires Apple Silicon macOS")
    import coremltools as ct
    import numpy as np
    full_layer = getattr(args, "full_layer", False)
    tensor_rank = getattr(args, "tensor_rank", None)
    tensor_percent = getattr(args, "tensor_percent", None)
    ffn_blocks = getattr(args, "ffn_blocks", None)
    check(tensor_rank is None or (not full_layer and not metal4),
          "Tensor bundles contain only Core ML FFNs")
    check(tensor_rank is not None or (tensor_percent is None and ffn_blocks is None),
          "Tensor split options require --tensor-rank")
    rank = 0 if tensor_rank is None else tensor_rank
    if full_layer:
        from .ane_layer import convert_layer
    elif tensor_rank is None:
        import torch

    with model.path.open("rb") as source:
        gguf_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    spec = model.spec(args.context)
    selected = sorted(set(args.layer))
    check(selected and all(0 <= layer < spec["layers"] for layer in selected),
          "Select one or more existing layers")
    memory = args.memory << 20
    check(0 < memory <= 1 << 40, "Invalid standalone rank memory budget")
    target = args.output.resolve()
    check(not target.exists(), "ANE bundle output already exists")
    with tempfile.TemporaryDirectory(prefix=".theta-ane-", dir=target.parent) as stage_tmp:
        root = Path(stage_tmp)
        ranks = 1 if tensor_rank is None else 2
        profiles = [dict(gpu=True, budget=memory, ns=1, network_ns=0) for _ in range(ranks)]
        plan = stage_files(model, spec, profiles, False, root, [""] * ranks,
                           tensor=tensor_rank is not None, tensor_percent=tensor_percent,
                           ffn_blocks=ffn_blocks)
        out = root / "bundle"
        out.mkdir(mode=0o700)
        known = set(selected)
        matrices = {}
        parts = {"ffn_gate", "ffn_up", "ffn_down", "ffn_swiglu"}
        if full_layer:
            parts.update({"attn_q", "attn_k", "attn_v", "attn_qkv", "attn_output", "attn_norm", "ffn_norm"})
        with (root / f"{rank}.bin").open("rb") as source:
            for tensor in plan["weights"][rank]:
                name = tensor["name"].split(".")
                rows, cols, kind = tensor["rows"], tensor["cols"], tensor["kind"]
                size = rows * stride(kind,cols)
                if (len(name) != 3 or name[0] != "blk" or int(name[1]) not in known
                        or name[-1] not in parts):
                    source.seek(size, 1)
                    continue
                raw = source.read(size)
                check(len(raw) == size, "Truncated rank tensor")
                if kind in (0, 1):
                    dense = np.frombuffer(raw, dtype="<f4" if kind == 0 else "<f2").astype(np.float32)
                elif kind == 8:
                    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1,34)
                    scale = blocks[:,:2].copy().view("<f2").astype(np.float32)
                    dense = (scale * blocks[:,2:].view(np.int8)).reshape(-1)
                else:
                    raise ValueError(f"ANE exporter supports F32, F16 and Q8_0, got {kind}")
                check(np.isfinite(dense).all(), "Invalid FFN weights")
                matrices.setdefault(int(name[1]), {})[name[-1]] = dense.reshape(rows,cols)

        if not full_layer and tensor_rank is None:
            class Ffn(torch.nn.Module):
                def __init__(self, gate, up, down):
                    super().__init__()
                    for name, mat in zip(("gate", "up", "down"), (gate, up, down), strict=True):
                        self.register_buffer(name, torch.from_numpy(mat))

                def forward(self, hidden):
                    return torch.nn.functional.linear(
                        torch.nn.functional.silu(torch.nn.functional.linear(hidden, self.gate))
                        * torch.nn.functional.linear(hidden, self.up), self.down)

        pinned_bytes = 0
        for layer in selected:
            group = matrices[layer]
            if full_layer:
                freq_bytes = 2 * spec["context"] * (spec["dim"] // spec["heads"])
                pinned_bytes += sum(weights.nbytes for weights in group.values()) + freq_bytes
                converted = convert_layer(spec, group)
            else:
                if "ffn_swiglu" in group:
                    gate, up = np.split(group["ffn_swiglu"], 2)
                else:
                    gate, up = group["ffn_gate"], group["ffn_up"]
                down = group["ffn_down"]
                width = spec["ffn"]
                if tensor_rank is not None:
                    cut = plan["tensor_layout"]["ffn_cuts"][layer]
                    width = cut if rank == 0 else width - cut
                check(gate.shape == up.shape == (width, spec["dim"])
                      and down.shape == (spec["dim"], width), "Invalid static ANE FFN shape")
                pinned_bytes += gate.nbytes + up.nbytes + down.nbytes
                if tensor_rank is not None:
                    converted = _convert_tensor_ffn(ct, np, gate, up, down)
                else:
                    graph = torch.jit.trace(Ffn(gate, up, down).eval(), torch.zeros(1, spec["dim"]))
                    converted = ct.convert(
                        graph, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                        inputs=[ct.TensorType(name="hidden", shape=(1,spec["dim"]),dtype=np.float32)],
                        outputs=[ct.TensorType(name="result",dtype=np.float32)],
                        compute_precision=ct.precision.FLOAT16,
                    )
            source = (root if metal4 else out) / f"{layer}.mlpackage"
            converted.save(str(source))
            if metal4:
                subprocess.run(["xcrun", "-sdk", "macosx", "metal-package-builder",
                                "-ml", str(source), "-o", str(out / f"{layer}.mtlpackage")], check=True)
        suffix = "mtlpackage" if metal4 else "mlpackage"
        packages = {str(layer): package_digest(out / f"{layer}.{suffix}") for layer in selected}
        manifest = dict(
            version=2, weights=plan["hashes"][rank], gguf_sha256=gguf_sha256, rank=rank,
            width=spec["dim"], shape=[1, spec["dim"]], input_type="fp32", output_type="fp32",
            compute_precision="fp16", converter=ct.__version__,
            layers=selected, bytes=pinned_bytes, context=args.context, packages=packages,
        )
        if tensor_rank is not None:
            manifest["tensor"] = True
        if full_layer:
            manifest.update(version=3, state_sequences=args.state_sequences,
                            kv_width=spec["kv"] * (spec["dim"] // spec["heads"]))
        if metal4:
            manifest["engine"] = "metal4"
        (out / "manifest.json").write_text(json.dumps(manifest))
        out.rename(target)
    return target
