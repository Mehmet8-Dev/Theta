"""Tiny deterministic GGUF generated locally, with no downloaded model."""

import argparse
import os
import struct
import tempfile
import unittest
from pathlib import Path

from theta_model.gguf import Model, name_bytes, quantize, stride
from theta_model.plan import schedule
from theta_model.runtime import Group


def fixture(path):
    dim, ffn = 32, 768
    fields = {
        "general.architecture": "llama",
        "llama.embedding_length": dim,
        "llama.attention.head_count": 4,
        "llama.block_count": 4,
        "llama.context_length": 32,
        "llama.feed_forward_length": ffn,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "tokenizer.ggml.model": "llama",
        "tokenizer.ggml.tokens": ["x", "<s>", "</s>", "▁", "a"],
        "tokenizer.ggml.scores": [0.0] * 5,
        "tokenizer.ggml.eos_token_id": 2,
    }

    def field(v):
        if isinstance(v, str):
            return struct.pack("<I", 8) + name_bytes(v)
        if isinstance(v, list):
            return struct.pack("<IIQ", 9, 8 if type(v[0]) is str else 6, len(v)) + b"".join(
                field(x)[4:] for x in v
            )
        return struct.pack("<If", 6, v) if type(v) is float else struct.pack("<II", 4, v)

    shapes = {"token_embd": (dim, 5), "output_norm": (dim,)}
    for i in range(4):
        for name in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_norm",
            "ffn_norm",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ]:
            shapes[f"blk.{i}.{name}"] = (
                (dim,)
                if name.endswith("norm")
                else (ffn, dim)
                if name == "ffn_down"
                else (dim, ffn if name.startswith("ffn") else dim)
            )
    h = struct.pack("<4sIQQ", b"GGUF", 3, len(shapes), len(fields)) + b"".join(
        name_bytes(k) + field(v) for k, v in fields.items()
    )
    data = bytearray()
    for key, shape in shapes.items():
        h += name_bytes(key + ".weight") + struct.pack(
            "<I" + "Q" * len(shape) + "IQ", len(shape), *shape, 0, len(data)
        )
        for i in range(shape[-1] if len(shape) > 1 else 1):
            value = 1.0 if len(shape) == 1 else (i + 1) * 0.003 if key == "token_embd" else 0.001
            data.extend(struct.pack("<f", value) * shape[0])
    path.write_bytes(h + bytes(-len(h) % 32) + data)


class Native(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tiny.gguf"
        fixture(self.path)
        self.model = Model(self.path)

    def test_truncated_and_misaligned(self):
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            Model(self.path)
        with self.assertRaises(ValueError):
            stride(12, 255)

    def test_schedule_respects_latency_and_memory(self):
        profiles = [dict(gpu=False, budget=1 << 24, ns=n, network_ns=0) for n in (1, 5)]
        spec = self.model.spec(32)
        self.assertEqual(schedule(self.model, spec, profiles, False)[0], [0, 3, 4])
        profiles[0]["budget"] = 1
        with self.assertRaisesRegex(ValueError, "memory"):
            schedule(self.model, spec, profiles, False)

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires stage executable")
    def test_packed_pipeline_reuse_and_failure(self):
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        for scheme in ("Q8_0", "Q4_K_M"):
            dest = self.path.with_name(scheme + ".gguf")
            quantize(self.model, dest, scheme, binary)
            with self.assertRaisesRegex(ValueError, "exists"):
                quantize(self.model, dest, scheme, binary)
            for ranks, hybrid in ((1, False), (3, False), (3, True)):
                args = argparse.Namespace(
                    ranks=ranks,
                    android=[],
                    hub="127.0.0.1",
                    context=32,
                    backends="cpu",
                    profile=None,
                    memory="32",
                    hybrid=hybrid,
                    window=2,
                    apk=False,
                )
                with Group(
                    Path(__file__).resolve().parents[1], binary, None, Model(dest), args
                ) as g:
                    for epoch in (1, 2):
                        out = g.generate("a", 3)
                        self.assertEqual(out["tokens"], [4, 4, 4])
                        self.assertEqual(out["profile"][0]["epoch"], epoch)
                    if hybrid:
                        g.jobs[0].kill()
                        g.jobs[0].wait()
                        with self.assertRaises((ValueError, OSError)):
                            g.generate("a", 3)
                        with self.assertRaisesRegex(ValueError, "Restart"):
                            g.generate("a", 3)
