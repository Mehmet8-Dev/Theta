"""Export static FFN subgraphs from a standalone Metal rank's exact GGUF weights."""
import json
import platform
import tempfile
from pathlib import Path

from .gguf import check, stride
from .plan import stage_files


def prepare(model, args):
    check(platform.system() == "Darwin" and platform.machine() == "arm64",
          "Core ML export requires Apple Silicon macOS")
    import coremltools as ct
    import numpy as np
    import torch

    spec = model.spec(args.context)
    selected = sorted(set(args.layer))
    check(selected and all(0 <= layer < spec["layers"] for layer in selected),
          "Select one or more existing FFN layers")
    memory = args.memory << 20
    check(0 < memory <= 1 << 40, "Invalid standalone rank memory budget")
    target = args.output.resolve()
    check(not target.exists(), "ANE bundle output already exists")
    with tempfile.TemporaryDirectory(prefix=".theta-ane-", dir=target.parent) as stage_tmp:
        root = Path(stage_tmp)
        plan = stage_files(model, spec, [dict(gpu=True,budget=memory,ns=1)], False, root, [""])
        out = root / "bundle"
        out.mkdir(mode=0o700)
        known = set(selected)
        matrices = {}
        with (root / "0.bin").open("rb") as source:
            for tensor in plan["weights"][0]:
                name = tensor["name"].split(".")
                rows, cols, kind = tensor["rows"], tensor["cols"], tensor["kind"]
                size = rows * stride(kind,cols)
                if (len(name) != 3 or name[0] != "blk" or int(name[1]) not in known
                        or name[-1] not in ("ffn_gate","ffn_up","ffn_down","ffn_swiglu")):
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
            if "ffn_swiglu" in group:
                gate, up = np.split(group["ffn_swiglu"], 2)
            else:
                gate, up = group["ffn_gate"], group["ffn_up"]
            down = group["ffn_down"]
            check(gate.shape == up.shape == (spec["ffn"], spec["dim"])
                  and down.shape == (spec["dim"],spec["ffn"]), "Invalid static ANE FFN shape")
            pinned_bytes += gate.nbytes + up.nbytes + down.nbytes
            graph = torch.jit.trace(Ffn(gate, up, down).eval(), torch.zeros(1, spec["dim"]))
            converted = ct.convert(
                graph, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                inputs=[ct.TensorType(name="hidden", shape=(1,spec["dim"]),dtype=np.float32)],
                outputs=[ct.TensorType(name="result",dtype=np.float32)],
                compute_precision=ct.precision.FLOAT16,
            )
            converted.save(str(out / f"{layer}.mlpackage"))
        (out / "manifest.json").write_text(json.dumps(dict(
            version=1, weights=plan["hashes"][0], width=spec["dim"],
            layers=selected, bytes=pinned_bytes, context=args.context,
        )))
        out.rename(target)
    return target
