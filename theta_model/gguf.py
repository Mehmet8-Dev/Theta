"""Theta GGUF v3 directory, block-preserving tensor slices and streaming writer."""

import math
import os
import struct
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

# (elements, bytes). K_M is a file policy, not an on-disk tensor type.
BLOCK = {
    0: (1, 4),
    1: (1, 2),
    30: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
}
TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def stride(t, k):
    check(t in BLOCK, f"Unsupported GGUF tensor type {t}")
    unit, size = BLOCK[t]
    check(k > 0 and k % unit == 0, "Invalid GGUF block width")
    return k // unit * size


def exact(f, n):
    b = f.read(n)
    check(len(b) == n, "Truncated GGUF or codec output")
    return b


def u(f, code):
    return struct.unpack("<" + code, exact(f, struct.calcsize("<" + code)))[0]


def string(f, limit=1 << 20):
    n = u(f, "Q")
    check(n <= limit, "Oversized GGUF string")
    return exact(f, n).decode()


def value(f, kind):
    if kind == 8:
        return string(f, 8 << 20)
    if kind == 9:
        elem, n = u(f, "I"), u(f, "Q")
        check(n <= 524288 and elem in (*TYPES, 8), "Unsupported metadata array")
        if elem == 8:
            out = []
            for _ in range(n):
                check(f.tell() < 64 << 20, "Metadata limit exceeded")
                out.append(string(f))
            return out
        code = "<" + str(n) + TYPES[elem]
        return struct.unpack(code, exact(f, struct.calcsize(code)))
    check(kind in TYPES, "Unknown GGUF metadata type")
    return u(f, TYPES[kind])


def aligned(n, alignment):
    return (n + alignment - 1) // alignment * alignment


class Model:
    def __init__(self, path):
        self.path = Path(path)
        self.meta, self.fields, self.tensors = {}, {}, {}
        with self.path.open("rb") as f:
            length = os.fstat(f.fileno()).st_size
            check(exact(f, 8) == b"GGUF\x03\0\0\0", "Expected little-endian GGUF v3")
            size, count = u(f, "Q"), u(f, "Q")
            check(0 < size <= 32768 and count <= 8192, "Invalid directory size")
            for _ in range(count):
                pos = f.tell()
                key = string(f, 1024)
                check(key not in self.meta, "Duplicate metadata")
                self.meta[key] = value(f, u(f, "I"))
                check(f.tell() <= 64 << 20, "Metadata too large")
                self.fields[key] = (pos, f.tell() - pos)
            self.align = self.meta.get("general.alignment", 32)
            check(
                type(self.align) is int and 1 <= self.align <= 4096 and self.align.bit_count() == 1,
                "Invalid alignment",
            )
            spans = []
            for _ in range(size):
                name = string(f, 256)
                dims = u(f, "I")
                check(
                    name not in self.tensors and dims in (1, 2),
                    "Invalid tensor name or dimension count",
                )
                shape = tuple(u(f, "Q") for _ in range(dims))
                k, n = shape[0], shape[-1] if dims == 2 else 1
                t, off = u(f, "I"), u(f, "Q")
                check(
                    0 < k <= 65536 and 0 < n <= 262144 and off % self.align == 0,
                    "Invalid tensor geometry",
                )
                spans.append((off, off + stride(t, k) * n))
                self.tensors[name] = (shape, t, off)
            self.data = aligned(f.tell(), self.align)
            end = 0
            for a, b in sorted(spans):
                check(end <= a and self.data + b <= length, "Overlapping or truncated tensors")
                end = b

    def spec(self, context):
        m = self.meta
        check(
            m.get("general.architecture") == "llama"
            and not any(
                k.startswith(
                    ("llama.rope.scaling.", "llama.expert_", "llama.attention.sliding_window")
                )
                for k in m
            ),
            "Expected dense Llama with standard RoPE and full attention",
        )
        h = m["llama.attention.head_count"]
        d = m["llama.embedding_length"]
        kv = m.get("llama.attention.head_count_kv", h)
        layers = m["llama.block_count"]
        f = m["llama.feed_forward_length"]
        check(
            all(
                type(v) is int and v > 0
                for v in (d, h, kv, layers, f, context, m["llama.context_length"])
            ),
            "Bad decoder dimensions",
        )
        check(
            d % h == 0
            and h % kv == 0
            and d // h % 2 == 0
            and d // h == m.get("llama.rope.dimension_count", d // h)
            and layers <= 256,
            "Unsupported head geometry",
        )
        vocab = len(m["tokenizer.ggml.tokens"])
        expected = {"token_embd.weight": (d, vocab), "output_norm.weight": (d,)}
        tied = "output.weight" not in self.tensors
        if not tied:
            expected["output.weight"] = (d, vocab)
        for i in range(layers):
            for key, shape in dict(
                attn_norm=(d,),
                attn_q=(d, d),
                attn_k=(d, d // h * kv),
                attn_v=(d, d // h * kv),
                attn_output=(d, d),
                ffn_norm=(d,),
                ffn_gate=(d, f),
                ffn_up=(d, f),
                ffn_down=(f, d),
            ).items():
                expected[f"blk.{i}.{key}.weight"] = shape
        check(
            expected == {k: v[0] for k, v in self.tensors.items()},
            "Unsupported or missing decoder tensors",
        )
        return dict(
            dim=d,
            heads=h,
            kv=kv,
            layers=layers,
            ffn=f,
            context=min(context, 8192, m["llama.context_length"]),
            vocab=vocab,
            eps=m["llama.attention.layer_norm_rms_epsilon"],
            base=m.get("llama.rope.freq_base", 10000.0),
            eos=m["tokenizer.ggml.eos_token_id"],
            tied=tied,
        )

    def blocks(self, f, name, rows=None, cols=None):
        shape, t, off = self.tensors[name]
        k, n = shape[0], shape[1] if len(shape) == 2 else 1
        a, b = rows or (0, n)
        c, d = cols or (0, k)
        row = stride(t, k)
        skip = stride(t, c) if c else 0
        take = stride(t, d - c)
        check(0 <= a < b <= n and 0 <= c < d <= k, "Invalid slice")
        start = self.data + off + a * row
        if isinstance(f, memoryview):
            end = start + (b-a-1)*row + skip + take
            check(end <= len(f), "Truncated weight slice")
            if take == row:
                yield f[start:end]
            else:
                for offset in range(start+skip, end, row):
                    yield f[offset:offset+take]
            return
        if take == row:
            f.seek(start)
            left = (b - a) * row
            while left:
                chunk = exact(f, min(left, 4 << 20))
                yield chunk
                left -= len(chunk)
        else:
            for idx in range(b - a):
                f.seek(start + idx * row + skip)
                yield exact(f, take)


def name_bytes(key):
    b = key.encode()
    return struct.pack("<Q", len(b)) + b


def policy(name, shape, t, scheme, layers):
    if len(shape) == 1:
        return t
    check(t in (0, 1, 30), "Quantization requires unquantized F32, F16 or BF16 source")
    if scheme == "Q4_K_M" and shape[0] % 256 == 0:
        # Preserve extra precision for output and a subset of sensitive V/down maps.
        if name == "output.weight":
            return 14
        if name.endswith((".attn_v.weight", ".ffn_down.weight")):
            i = int(name.split(".")[1])
            if i < max(1, layers // 8) or i >= layers - layers // 8 or i % 3 == 1:
                return 14
        return 12
    return 8 if shape[0] % 32 == 0 else t


def quantize(model, target, scheme, binary):
    check(scheme in ("Q8_0", "Q4_K_M"), "Unknown quantization")
    model.spec(128)
    target = Path(target)
    check(not target.exists(), "Output already exists")
    directory = []
    offset = 0
    histogram = {}
    for name, (shape, t, _) in model.tensors.items():
        new = policy(name, shape, t, scheme, model.meta["llama.block_count"])
        histogram[new] = histogram.get(new, 0) + 1
        directory.append((name, shape, t, new, offset))
        offset = aligned(offset + stride(new, shape[0]) * math.prod(shape[1:]), model.align)
    check(
        8 in histogram if scheme == "Q8_0" else 12 in histogram,
        "No compatible blocks for the selected quantization",
    )
    replace = {
        "general.file_type": 15 if scheme == "Q4_K_M" else 7,
        "general.quantization_version": 2,
    }
    with model.path.open("rb") as src, NamedTemporaryFile(dir=target.parent) as out:
        out.write(
            struct.pack(
                "<4sIQQ", b"GGUF", 3, len(directory), len(model.fields.keys() | replace.keys())
            )
        )
        for key, (pos, n) in model.fields.items():
            if key not in replace:
                src.seek(pos)
                out.write(exact(src, n))
        for key, val in replace.items():
            out.write(name_bytes(key) + struct.pack("<II", 4, val))
        for name, shape, _, new, off in directory:
            out.write(name_bytes(name) + struct.pack("<I", len(shape)))
            for dim in shape:
                out.write(struct.pack("<Q", dim))
            out.write(struct.pack("<IQ", new, off))
        base = aligned(out.tell(), model.align)
        with subprocess.Popen(
            [binary, "pack"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as codec:
            for name, shape, t, new, off in directory:
                out.seek(base + off)
                if new == t:
                    for chunk in model.blocks(src, name):
                        out.write(chunk)
                    continue
                src.seek(model.data + model.tensors[name][2])
                remaining = math.prod(shape)
                while remaining:
                    n = min(remaining, 262144)
                    codec.stdin.write(struct.pack("<III", t, new, n))
                    codec.stdin.write(exact(src, stride(t, n)))
                    codec.stdin.flush()
                    out.write(exact(codec.stdout, stride(new, n)))
                    remaining -= n
            codec.stdin.close()
            check(codec.wait(timeout=10) == 0, "Theta quantizer failed")
        out.flush()
        os.fsync(out.fileno())
        Model(out.name).spec(128)
        os.link(out.name, target)
    return dict(bytes=target.stat().st_size, types=histogram)
