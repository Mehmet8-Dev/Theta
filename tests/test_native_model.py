"""Tiny deterministic GGUF generated locally, with no downloaded model."""

import argparse
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from benchmarks.inference.ahtp_path import critical_path
from theta_model.android import probe_result
from theta_model.gguf import Model, name_bytes, quantize, stride
from theta_model.plan import schedule, stage_files, tensor_layout, tensor_parts
from theta_model.runtime import Group


def fixture(path, dim=32, ffn=768, context=32, kind=0, *, heads=4, layers=4):
    fields = {
        "general.architecture": "llama",
        "llama.embedding_length": dim,
        "llama.attention.head_count": heads,
        "llama.block_count": layers,
        "llama.context_length": context,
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
    for i in range(layers):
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
        dtype = kind if len(shape) > 1 else 0
        h += name_bytes(key + ".weight") + struct.pack(
            "<I" + "Q" * len(shape) + "IQ", len(shape), *shape, dtype, len(data)
        )
        for i in range(shape[-1] if len(shape) > 1 else 1):
            value = 1.0 if len(shape) == 1 else (i + 1) * 0.003 if key == "token_embd" else 0.001
            data.extend(struct.pack("<e" if dtype == 1 else "<f", value) * shape[0])
    path.write_bytes(h + bytes(-len(h) % 32) + data)


class Native(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tiny.gguf"
        fixture(self.path)
        self.model = Model(self.path)

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires stage executable")
    def test_tp2_sequence_prefill_and_low_bit_communication(self):
        from unittest.mock import patch

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        repo = Path(__file__).resolve().parents[1]
        options = dict(op="run", ranks=2, android=[], apk=False, tensor=True, tensor_sync="full",
                       hub="127.0.0.1", context=32, backends="cpu", profile=None,
                       memory="32", hybrid=False, window=4)
        ids = [1, 3, 4, 0, 4, 3, 4]
        with patch("theta_model.runtime.stage_probe", return_value=dict(backend="cpu:theta", ns=1)):
            with Group(repo, binary, None, self.model, argparse.Namespace(**options)) as g:
                expected = g.generate("", 4, replay_ids=ids)["tokens"]
            for mode, counter in [("fp32", None), ("int8", "int8"), ("int4", "int4"), ("q4", "int4")]:
                with self.subTest(mode=mode):
                    args = argparse.Namespace(**options, sequence_parallel=True, activation=mode)
                    with Group(repo, binary, None, self.model, args) as g:
                        result = g.generate("", 4, replay_ids=ids)
                        self.assertEqual(result["tokens"], expected)
                        for rank in result["profile"]:
                            self.assertEqual(rank["sequence_parallel_rows"], len(ids))
                            if counter:
                                wire = rank["activation_tx"]
                                self.assertGreater(wire[counter], 0)
                                self.assertLess(wire["bytes"], wire["fp32_bytes"])

    @unittest.skipUnless(
        all(os.getenv(key) for key in ("THETA_STAGE_BIN", "THETA_SP_GGUF", "THETA_SP_GPU_BACKENDS")),
        "requires a stage executable, real GGUF and two explicit GPU backends",
    )
    def test_real_gguf_gpu_sequence_parallel_matches_cpu_for_each_wire_format(self):
        from unittest.mock import patch
        from theta_model.runtime import stage_probe

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        repo = Path(__file__).resolve().parents[1]
        model = Model(Path(os.environ["THETA_SP_GGUF"]))
        backends = os.environ["THETA_SP_GPU_BACKENDS"]
        prompts = ("Once upon a time there was a little dog named Max.",
                   "The little bird flew over the green tree.")
        options = dict(op="run", ranks=2, android=[], apk=False, tensor=True, tensor_sync="full",
                       hub="127.0.0.1", context=48, profile=None,
                       memory=os.getenv("THETA_SP_MEMORY_MIB", "512"), hybrid=False, window=4)
        if chunk := os.getenv("THETA_SP_PREFILL_CHUNK"):
            options["prefill_chunk"] = int(chunk)
        expect_mapped_ffn = os.getenv("THETA_SP_EXPECT_MAPPED_FFN") == "1"
        expect_gpu_int8 = os.getenv("THETA_SP_EXPECT_GPU_INT8") == "1"
        row_bytes = model.spec(options["context"])["dim"] * 4

        def identity_only(command):
            self.assertIn("identity", command)
            return stage_probe(command)

        modes = ("fp32", "int8", "int4")
        if expect_gpu_int8:
            modes = ("int8",)
        elif expect_mapped_ffn:
            modes = ("fp32",)
        with patch("theta_model.runtime.stage_probe", side_effect=identity_only):
            for mode in modes:
                with self.subTest(mode=mode):
                    shared = dict(**options, sequence_parallel=True, activation=mode)
                    with Group(repo, binary, None, model, argparse.Namespace(**shared, backends="cpu")) as cpu:
                        expected = [cpu.generate(prompt, 6)["tokens"] for prompt in prompts]
                    with Group(repo, binary, None, model, argparse.Namespace(**shared, backends=backends)) as gpu:
                        self.assertTrue(all(not row["ready"].startswith("cpu:") for row in gpu.ready))
                        for prompt, tokens in zip(prompts, expected, strict=True):
                            result = gpu.generate(prompt, 6)
                            self.assertEqual(result["tokens"], tokens)
                            for row in result["profile"]:
                                self.assertGreater(row["sequence_parallel_rows"], 1)
                                self.assertGreater(row["sequence_parallel_gpu_projections"], 0)
                                batches = row["sequence_parallel_ffn_batches"]
                                batched_rows = row["sequence_parallel_ffn_batched_rows"]
                                mapped_bytes = row["sequence_parallel_ffn_mapped_bytes"]
                                self.assertGreaterEqual(batched_rows, 2 * batches)
                                if expect_mapped_ffn and not expect_gpu_int8:
                                    self.assertGreater(batches, 0)
                                    self.assertEqual(mapped_bytes, batched_rows * row_bytes)
                                if expect_gpu_int8:
                                    self.assertGreater(row["sequence_parallel_int8_attention"], 0)
                                    self.assertEqual(row["sequence_parallel_int8_ffn"], batches)
                                    self.assertGreater(batches, 0)
                                    self.assertEqual(mapped_bytes, 0)
                                    merges = row["sequence_parallel_int8_attention"] + row["sequence_parallel_int8_ffn"]
                                    self.assertEqual(row["sequence_parallel_gpu_gathers"], merges)
                                    self.assertEqual(row["sequence_parallel_gpu_residual_merges"], merges)
                                if mode != "fp32":
                                    wire = row["activation_tx"]
                                    self.assertGreater(wire[mode], 0)
                                    self.assertLess(wire["bytes"], wire["fp32_bytes"])

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires stage executable")
    def test_phase_groups_import_kv_across_different_layer_cuts(self):
        from concurrent.futures import ThreadPoolExecutor
        from theta_model.phases import open_phases

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        repo = Path(__file__).resolve().parents[1]
        options = dict(op="run", groups=1, ranks=1, android=[], apk=False, tensor=False,
                       hub="127.0.0.1", context=32, backends="cpu", profile=None,
                       memory="32", hybrid=False, window=2)
        prompts = ["aaaa", "aaa"]
        with Group(repo, binary, None, self.model, argparse.Namespace(**options)) as cold:
            expected = [cold.generate(p, 4)["tokens"] for p in prompts]
        for split in ("2,1", "1,2"):
            with self.subTest(split=split), open_phases(
                repo, binary, None, self.model, argparse.Namespace(**options, phase_split=split)
            ) as phases, ThreadPoolExecutor(2) as executor:
                outputs = list(executor.map(lambda p: phases.generate(p, 4), prompts))
                self.assertEqual([o["tokens"] for o in outputs], expected)
                self.assertNotEqual(phases.source.plan["cuts"], phases.target.plan["cuts"])
                for row in outputs:
                    self.assertEqual(row["phase_handoff"]["mode"], "split")
                    self.assertEqual(row["phase_handoff"]["imported_tokens"], len(row["input_ids"]))
                    self.assertTrue(all(r["kv_imported_tokens"] == len(row["input_ids"])
                                        for r in row["decode_profile"]))
                self.assertEqual(list(phases.root.iterdir()), [])

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires stage executable")
    def test_corrupt_kv_handoff_replays_without_publishing_target_tokens(self):
        from unittest.mock import patch
        from theta_model.phases import open_phases

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        repo = Path(__file__).resolve().parents[1]
        args = argparse.Namespace(op="run", groups=1, ranks=1, android=[], apk=False, tensor=False,
                                  hub="127.0.0.1", context=32, backends="cpu", profile=None,
                                  memory="32", hybrid=False, window=1, phase_split="2,1")
        for kind in ("checksum", "truncated", "wrong-source"):
            with self.subTest(kind=kind), open_phases(repo, binary, None, self.model, args) as phases:
                expected = phases.source.generate("aaaa", 4)["tokens"]
                original = phases.target.generate

                def corrupt(*args, **kwargs):
                    transfer = kwargs["handoff"]
                    path = phases.root / transfer["id"] / "0.kv"
                    if kind == "wrong-source":
                        transfer["source"] = "ae" * 32
                    else:
                        data = bytearray(path.read_bytes())
                        if kind == "truncated":
                            data.pop()
                        else:
                            data[-1] ^= 1
                        path.write_bytes(data)
                    return original(*args, **kwargs)

                with patch.object(phases.target, "generate", side_effect=corrupt):
                    row = phases.generate("aaaa", 4)
                self.assertEqual(row["phase_handoff"]["mode"], "prefill_replay")
                self.assertEqual(row["tokens"], expected)
                self.assertFalse(phases.target.valid)
                self.assertEqual(list(phases.root.iterdir()), [])

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires stage executable")
    def test_private_cpu_prefix_cache_matches_cold_requests_and_is_process_local(self):
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        repo = Path(__file__).resolve().parents[1]
        options = dict(op="run", ranks=1, android=[], apk=False, tensor=False, hub="127.0.0.1",
                       context=32, backends="cpu", profile=None, memory="32", hybrid=False, window=2)
        prompts = ([1, 4, 4, 3], [1, 4, 4, 3], [1, 4, 3, 4], [4, 4, 3, 4])
        with Group(repo, binary, None, self.model, argparse.Namespace(**options)) as cold:
            baseline = [cold.generate("", 3, replay_ids=ids)["tokens"] for ids in prompts]
        args = argparse.Namespace(**options, prefix_cache=True)
        with Group(repo, binary, None, self.model, args) as warm:
            for ids, expected, hit in zip(prompts, baseline, [0, 3, 2, 0]):
                result = warm.generate("", 3, replay_ids=ids)
                self.assertEqual(result["tokens"], expected)
                self.assertEqual(result["profile"][0]["prefix_hit_tokens"], hit)
        with Group(repo, binary, None, self.model, args) as new_owner:
            result = new_owner.generate("", 3, replay_ids=prompts[-1])
            self.assertEqual(result["profile"][0]["prefix_hit_tokens"], 0)
        with self.assertRaisesRegex(ValueError, "private, untraced"):
            Group(repo, binary, None, self.model,
                  argparse.Namespace(**(options | {"op": "serve"}), prefix_cache=True))

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires stage executable")
    def test_alternate_tensor_collectives_match_direct_tokens(self):
        from unittest.mock import patch

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        repo = Path(__file__).resolve().parents[1]
        options = dict(ranks=2, android=[], apk=False, tensor=True, tensor_sync="ffn",
                       hub="127.0.0.1", context=32, backends="cpu", profile=None,
                       memory="32", hybrid=False, window=1)
        routes = [["rank0"], ["rank1"]]
        profile = self.path.with_name("links.json")
        profile.write_text(json.dumps([
            {"route": route, "links": {str(1 - rank): {
                "route": [route, routes[1 - rank]],
                "decode": {"128": {"wire": 100}, "64": {"wire": 5}},
            }}} for rank, route in enumerate(routes)
        ]))
        results = []
        with patch("theta_model.runtime.stage_probe", return_value=dict(backend="cpu:theta", ns=1)):
            for algorithm in ("direct", "ring", "recursive", "tree", "auto"):
                args = argparse.Namespace(**(options | {"profile": profile if algorithm == "auto" else None}),
                                          collective=algorithm)
                with Group(repo, binary, None, self.model, args) as group:
                    expected = "ring" if algorithm == "auto" else algorithm
                    self.assertTrue(all(stage["collective"] == expected for stage in group.ready))
                    results.append(group.generate("aa", 3)["tokens"])
            for mode in ("int8", "int4"):
                with self.subTest(ring_activation=mode):
                    args = argparse.Namespace(**options, collective="ring", activation=mode)
                    with Group(repo, binary, None, self.model, args) as group:
                        response = group.generate("aa", 3)
                        self.assertEqual(response["tokens"], results[0])
                        for rank in response["profile"]:
                            wire = rank["activation_tx"]
                            self.assertGreater(wire[mode], 0)
                            self.assertLess(wire["bytes"], wire["fp32_bytes"])
        self.assertEqual(results, [results[0]] * 5)

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires stage executable")
    def test_head_split_tied_weights_and_remote_winner(self):
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        args = argparse.Namespace(
            android=[], ranks=2, apk=False, tensor=True, tensor_sync="head", tensor_percent=60,
            hub="127.0.0.1", context=32, backends="cpu", profile=None, memory="32",
            hybrid=False, window=2,
        )
        with Group(Path(__file__).resolve().parents[1], binary, None, self.model, args) as g:
            self.assertEqual(g.plan["head_cut"], 3)
            self.assertEqual(g.plan["cuts"], [0, 4, 4])
            for _ in range(2):
                result = g.generate("a", 3)
                self.assertEqual(result["tokens"], [4, 4, 4])
                self.assertEqual(result["profile"][1]["layers"], 0)
                self.assertEqual(result["thermal"]["effective"], 1)
        args.activation = "int8"
        with self.assertRaisesRegex(ValueError, "FP32"):
            Group(Path(__file__).resolve().parents[1], binary, None, self.model, args)

    @unittest.skipUnless(
        os.getenv("THETA_STAGE_BIN") and os.getenv("THETA_TEST_DENSE_GPU"),
        "requires a stage executable and a Metal or Vulkan device",
    )
    def test_dense_resident_chain_matches_cpu_and_releases_kv(self):
        repo = Path(__file__).resolve().parents[1]
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        options = dict(ranks=1, android=[], hub="127.0.0.1", context=32,
                       profile=None, memory="64", hybrid=False, window=4, apk=False)
        for kind in (0, 1):
            with self.subTest(kind=kind):
                fixture(self.path, dim=256, ffn=384, kind=kind)
                model = Model(self.path)
                batch = [("aa", 2), ("a", 2)]
                with Group(repo, binary, None, model, argparse.Namespace(**options, backends="cpu")) as g:
                    cpu = g.generate("aaa", 3, batch)
                gpu = argparse.Namespace(**options, backends=os.environ["THETA_TEST_DENSE_GPU"])
                with Group(repo, binary, None, model, gpu) as g:
                    self.assertGreater(g.ready[0]["pipeline_rows"], 0)
                    for _ in range(2):
                        row = g.generate("aaa", 3, batch)
                        self.assertEqual(row["tokens"], cpu["tokens"])
                        self.assertEqual(row["batch"], cpu["batch"])
                        stats = row["profile"][0]
                        self.assertGreater(stats["gpu_resident_layers"], 0)
                        self.assertGreater(stats["gpu_resident_tokens"], 0)
                        self.assertEqual(stats["kv_gpu_pages"]["live"], 0)

    @unittest.skipUnless(
        os.getenv("THETA_STAGE_BIN") and os.getenv("THETA_TEST_DENSE_GPU"),
        "requires stage and a Metal or Vulkan adapter",
    )
    def test_large_dense_gguf_stays_resident_across_stripes(self):
        repo = Path(__file__).resolve().parents[1]
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        options = dict(ranks=1, android=[], hub="127.0.0.1", context=32,
                       profile=None, memory="96", hybrid=False, window=4, apk=False)
        # FP32 resident matrices exceed the Vulkan 4 MiB stripe size,
        # including when weights arrive as F16 and expand during upload.
        for kind in (0, 1):
            with self.subTest(kind=kind):
                fixture(self.path, dim=1088, ffn=1103, kind=kind, heads=17, layers=1)
                model = Model(self.path)
                batch = [("aa", 2)]
                with Group(repo, binary, None, model, argparse.Namespace(**options, backends="cpu")) as g:
                    cpu = g.generate("aaa", 3, batch)
                args = argparse.Namespace(**options, backends=os.environ["THETA_TEST_DENSE_GPU"])
                with Group(repo, binary, None, model, args) as g:
                    self.assertGreater(g.ready[0]["pipeline_rows"], 0)
                    result = g.generate("aaa", 3, batch)
                    self.assertEqual(result["tokens"], cpu["tokens"])
                    self.assertEqual(result["batch"], cpu["batch"])
                    stats = result["profile"][0]
                    self.assertGreater(stats["gpu_resident_layers"], 0)
                    self.assertGreater(stats["gpu_resident_tokens"], 0)
                    self.assertEqual(stats["kv_gpu_pages"]["live"], 0)

    @unittest.skipUnless(
        os.getenv("THETA_STAGE_BIN") and os.getenv("THETA_TEST_VULKAN"),
        "requires stage executable and a physical Vulkan adapter",
    )
    def test_ffn_sync_and_compact_reduction(self):
        from unittest.mock import patch

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        fixture(self.path, dim=512)
        dest = self.path.with_name("tensor.gguf")
        quantize(Model(self.path), dest, "Q4_K_M", binary)
        args = argparse.Namespace(
            ranks=2, tensor=True, android=[], hub="127.0.0.1", context=32, backends="vulkan:0",
            profile=None, memory="128", hybrid=False, window=4, apk=False,
        )
        with patch("theta_model.runtime.stage_probe", return_value=dict(backend="vulkan:0", ns=1)):
            for sync, mode in [
                ("full", "fp32"), ("auto", "fp32"), ("ffn", "auto"),
                ("ffn", "fp16"), ("ffn", "bf16"), ("ffn", "int8"),
            ]:
                args.trace_position = None
                args.tensor_sync, args.activation = sync, mode
                with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
                    for width in (4, 1):
                        args.window = width
                        result = g.generate("a", 2, [("a", 2)] * (width - 1))
                        for stats in result["profile"]:
                            self.assertGreater(stats["layers"], 0)
                            factor = 2 if sync == "full" else 1
                            self.assertEqual(stats["all_reduce"], factor * stats["layers"])
                            self.assertEqual(stats["gpu_reductions"], stats["all_reduce"])
                            tx = stats["activation_tx"]
                            self.assertGreater(tx["bytes"], 0)
                            self.assertEqual(tx["bytes"] < tx["fp32_bytes"], mode != "fp32")
                            self.assertLessEqual(stats["tensor_rx_early"], stats["tensor_resident_layers"])
                            if width == 1 and sync != "full":
                                self.assertEqual(stats["tensor_resident_layers"], stats["layers"])
                                self.assertEqual(stats["cpu_jobs"], 0)
                                if mode != "auto":
                                    self.assertEqual(tx[mode], stats["layers"])
                    if sync == "ffn":
                        args.trace_position = 0
                        serial = g.generate("a", 2)
                        for stats in serial["profile"]:
                            self.assertEqual(stats["all_reduce"], stats["layers"])
                            self.assertEqual(stats["gpu_reductions"], 0)
                    if sync == "full":
                        reference = result["tokens"]
                    elif mode == "fp32":
                        self.assertEqual(reference, result["tokens"])

    @unittest.skipUnless(
        os.getenv("THETA_STAGE_BIN") and os.getenv("THETA_TEST_VULKAN"),
        "requires stage executable and a physical Vulkan adapter",
    )
    def test_pipeline_overlap_preserves_order_and_releases_slots(self):
        from unittest.mock import patch

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        fixture(self.path, dim=256, context=96)
        dest = self.path.with_name("pipeline.gguf")
        quantize(Model(self.path), dest, "Q4_K_M", binary)
        args = argparse.Namespace(
            ranks=2, android=[], hub="127.0.0.1", context=96, backends="vulkan:0",
            profile=None, memory="128", hybrid=False, window=4, apk=False,
        )
        with patch("theta_model.runtime.stage_probe", return_value=dict(backend="vulkan:0", ns=1)):
            for ranks in (2, 3):
                args.ranks = ranks
                with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
                    # Vary both positions and EOS limits, including a partial final window.
                    batch = [("a" * (1 + i % 3), 1 + i % 3) for i in range(15)]
                    for stage in g.ready:
                        self.assertTrue(stage.pop("window_ack"))
                    args.pipeline_depth = 1
                    reference = g.generate("a", 3, batch)
                    self.assertTrue(all(s["pipeline"]["rounds"] == 0 for s in reference["profile"]))
                    self.assertTrue(all(s["ack_windows"] == 0 for s in reference["profile"]))
                    for stage in g.ready:
                        stage["window_ack"] = True
                    args.pipeline_depth = 4
                    result = g.generate("a", 3, batch)
                    self.assertEqual(reference["tokens"], result["tokens"])
                    self.assertEqual(reference["batch"], result["batch"])
                    for stats in result["profile"]:
                        self.assertGreater(stats["ack_windows"], 0)
                        pipeline = stats["pipeline"]
                        self.assertEqual(pipeline["depth"], 4)
                        self.assertGreater(pipeline["rounds"], 0)
                        self.assertTrue(2 <= pipeline["peak_windows"] <= 4)
                        self.assertGreaterEqual(pipeline["peak_phases"], 2)
                        self.assertEqual(stats["gpu_shared_tx"], stats["tcp_owned_tx"])
                        self.assertEqual(stats["kv_gpu_pages"]["live"], 0)
                        self.assertGreater(stats["gpu_attention_batches"], 0)
                    for sender, receiver in zip(result["profile"], result["profile"][1:]):
                        self.assertEqual(sender["tcp_owned_tx"], receiver["gpu_shared_rx"])
                    if ranks == 2:
                        args.window = 2
                        args.pipeline_depth = 3
                        waiting = [dict(input=g.tokens.encode("a"), count=1) for _ in range(8)]
                        finished = []
                        live = g.generate(
                            "a", 4, admit=lambda capacity: waiting.pop() if waiting else None,
                            complete=lambda seq, row: finished.append((seq, row["tokens"])),
                        )
                        self.assertEqual(sorted(finished), [(0, [4] * 4)] + [(i, [4]) for i in range(1, 9)])
                        self.assertTrue(all(s["pipeline"]["depth"] == 3 for s in live["profile"]))
                        self.assertTrue(all(s["kv_gpu_pages"]["live"] == 0 for s in live["profile"]))
                        args.window = 4
                        args.pipeline_depth = 4
                    # A peer without the new capability keeps every rank at depth one.
                    g.ready[-1].pop("pipeline_rows")
                    legacy = g.generate("a", 2, [("aa", 1)])
                    self.assertTrue(all(s["pipeline"]["depth"] == 1 for s in legacy["profile"]))
                    self.assertEqual(legacy["tokens"], [4, 4])

    @unittest.skipUnless(
        os.getenv("THETA_STAGE_BIN") and os.getenv("THETA_TEST_VULKAN"),
        "requires stage executable and a physical Vulkan adapter",
    )
    def test_mixed_resident_dag(self):
        from unittest.mock import patch

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        fixture(self.path, dim=256)
        dest = self.path.with_name("mixed.gguf")
        quantize(Model(self.path), dest, "Q4_K_M", binary)
        model = Model(dest)
        self.assertEqual([model.tensors[f"blk.0.attn_{op}.weight"][1] for op in "qkv"], [12, 12, 14])
        args = argparse.Namespace(
            ranks=1, android=[], hub="127.0.0.1", context=32, backends="vulkan:0",
            profile=None, memory="128", hybrid=False, window=1, apk=False,
        )
        with patch("theta_model.runtime.stage_probe", return_value=dict(backend="vulkan:0", ns=1)):
            for ranks in (1, 2):
                args.ranks = ranks
                with Group(Path(__file__).resolve().parents[1], binary, None, model, args) as g:
                    args.window = 1
                    args.trace_position = 0
                    reference = g.generate("a", 3)
                    for stats in reference["profile"]:
                        self.assertEqual(stats["dag_resident_nodes"], 0)
                    args.trace_position = None
                    for width in (1, 4):
                        args.window = width
                        result = g.generate("a", 3, [("a", 3)] * (width - 1))
                        for row in [result, *result["batch"]]:
                            self.assertEqual(row["tokens"], reference["tokens"])
                        for stats in result["profile"]:
                            self.assertGreater(stats["dag_resident_nodes"], 0)
                            self.assertEqual(stats["dag_resident_nodes"], stats["gpu_resident_readbacks"])
                            self.assertEqual(stats["gpu_resident_layers"], stats["layers"])
                            self.assertEqual(stats["kv_gpu_pages"]["live"], 0)
                            if ranks == 2:
                                self.assertGreater(stats["tcp_owned_tx"], 0)
                                self.assertEqual(stats["tcp_owned_tx"], stats["gpu_shared_tx"])

    @unittest.skipUnless(
        os.getenv("THETA_STAGE_BIN") and os.getenv("THETA_TEST_VULKAN"),
        "requires stage executable and a physical Vulkan adapter",
    )
    def test_four_lane_vulkan(self):
        from unittest.mock import patch

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        fixture(self.path, dim=256, ffn=768)
        dest = self.path.with_name("gpu.gguf")
        quantize(Model(self.path), dest, "Q8_0", binary)
        args = argparse.Namespace(
            ranks=1, android=[], hub="127.0.0.1", context=32, backends="vulkan:0",
            profile=None, memory="128", hybrid=False, window=4, apk=False,
        )
        # Fixed placement. Only the planner cost probe is stubbed.
        with patch("theta_model.runtime.stage_probe", return_value=dict(backend="vulkan:0", ns=1)):
            with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
                batch = [("aa", 1), ("a", 3), ("aaa", 2)]
                aligned = g.generate("a", 2, [("a", 2)] * 3)
                self.assertEqual(aligned["profile"][0]["gpu_resident_tokens"], 8)
                self.assertTrue(all(row["tokens"] == [4, 4] for row in aligned["batch"]))
                four = g.generate("a", 2, batch)
                prefill = g.generate("aaaaa", 2)
                for row in (four, prefill):
                    stats = row["profile"][0]
                    self.assertGreater(stats["gpu_resident_readbacks"], 0)
                    self.assertGreaterEqual(
                        stats["gpu_resident_layers"], 4 * stats["gpu_resident_readbacks"]
                    )
                self.assertGreater(four["profile"][0]["gpu_attention_batches"], 0)
                self.assertEqual(prefill["profile"][0]["gpu_attention_batches"], 0)
                args.window = 1
                serial = g.generate("a", 2)
                stats = serial["profile"][0]
                self.assertEqual(stats["gpu_resident_tokens"], 2)
                self.assertEqual(stats["gpu_resident_layers"], stats["layers"])
                self.assertEqual(4 * stats["gpu_resident_readbacks"], stats["layers"])
                args.trace_position = 0
                traced = g.generate("a", 2)
                self.assertEqual(traced["profile"][0]["gpu_resident_layers"], 0)
                self.assertEqual(serial["tokens"], traced["tokens"])
                args.trace_position = None
                for row, reference in (
                    (four, g.generate("a", 2, batch)),
                    (prefill, g.generate("aaaaa", 2)),
                ):
                    profile = row["profile"][0]
                    self.assertEqual(profile["peak_lanes"], 4)
                    self.assertGreater(profile["deferred"], 0)
                    self.assertGreater(profile["gpu_ffn_batches"], 0)
                    self.assertGreaterEqual(profile["gpu_ffn_rows"], 2 * profile["gpu_ffn_batches"])
                    self.assertEqual(profile["kv_gpu_pages"]["live"], 0)
                    self.assertEqual(profile["kv_gpu_pages"]["allocations"], profile["layers"])
                    self.assertEqual(reference["profile"][0]["gpu_ffn_batches"], 0)
                    self.assertEqual(row["tokens"], reference["tokens"])
                    self.assertEqual(row["batch"], reference["batch"])

        args.ranks = 2
        with patch("theta_model.runtime.stage_probe", return_value=dict(backend="vulkan:0", ns=1)):
            with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
                pipeline = g.generate("a", 2, batch)
                self.assertEqual(pipeline["tokens"], four["tokens"])
                self.assertEqual(pipeline["batch"], four["batch"])
                sender, receiver = pipeline["profile"]
                self.assertGreater(sender["gpu_shared_tx"], 0)
                self.assertEqual(sender["gpu_shared_tx"], receiver["gpu_shared_rx"])
                self.assertEqual(receiver["gpu_shared_tx"], receiver["gpu_shared_rx"])
                for stats in pipeline["profile"]:
                    self.assertTrue(all(stats["gpu_shared_slots"]))
                    self.assertEqual(stats["tcp_owned_tx"], stats["gpu_shared_tx"])
                    self.assertEqual(stats["gpu_ahb_windows"], 0)
                    self.assertGreater(stats["gpu_resident_layers"], 0)
                    self.assertEqual(stats["gpu_resident_tokens"], 0)
                    self.assertEqual(stats["kv_gpu_pages"]["live"], 0)
        args.tensor = True
        args.window = 4
        args.vocab_shards = "pc"
        args.reduce_block = 512
        with patch("theta_model.runtime.stage_probe", return_value=dict(backend="vulkan:0", ns=1)):
            with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
                split = g.generate("a", 2, batch)
                self.assertTrue(all(r["gpu_ffn_batches"] for r in split["profile"]))
                self.assertTrue(all(r["gpu_attention_batches"] for r in split["profile"]))
                self.assertEqual(split["tokens"], four["tokens"])
                self.assertEqual(split["batch"], four["batch"])
                self.assertTrue(all(r["gpu_reductions"] == 0 for r in split["profile"]))
            args.reduce_block = None
            with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
                for width in (4, 1):
                    args.window = width
                    reduced = g.generate("a", 2, batch)
                    self.assertEqual(reduced["tokens"], split["tokens"])
                    self.assertEqual(reduced["batch"], split["batch"])
                    for stats in reduced["profile"]:
                        self.assertGreater(stats["gpu_reductions"], 0)
                        self.assertEqual(stats["gpu_reductions"], 2 * stats["layers"])
                        self.assertEqual(stats["gpu_reductions"], stats["all_reduce"])
                        self.assertEqual(stats["tcp_owned_tx"], stats["gpu_reductions"])
                        self.assertEqual(stats["kv_gpu_pages"]["live"], 0)
                args.trace_position = 0
                traced = g.generate("a", 2)
                self.assertEqual(traced["tokens"], reduced["tokens"])
                self.assertTrue(all(r["gpu_reductions"] == 0 for r in traced["profile"]))

    @unittest.skipUnless(
        all(os.getenv(key) for key in (
            "THETA_STAGE_BIN", "THETA_ARM_STAGE", "THETA_AHB_SERIAL", "THETA_AHB_HUB",
        )), "requires a paired AHB-capable Android Vulkan device and host Vulkan",
    )
    def test_android_hardware_buffer_pipeline(self):
        from unittest.mock import patch

        host = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        arm = Path(os.environ["THETA_ARM_STAGE"]).resolve()
        fixture(self.path, dim=256, ffn=768)
        packed = self.path.with_name("android.gguf")
        quantize(Model(self.path), packed, "Q8_0", host)
        args = argparse.Namespace(
            ranks=1, android=[os.environ["THETA_AHB_SERIAL"]], android_only=False,
            hub=os.environ["THETA_AHB_HUB"], context=32, backends="vulkan:0",
            profile=None, memory="128", hybrid=False, window=4, apk=False,
        )
        with (
            patch("theta_model.runtime.stage_probe", return_value=dict(backend="vulkan:0", ns=1)),
            patch("theta_model.runtime.wireless_rtt", return_value=1),
            Group(Path(__file__).resolve().parents[1], host, arm, Model(packed), args) as group,
        ):
            result = group.generate("a", 3, [("a", 3)] * 3)
            self.assertTrue(all(r["tokens"] == [4] * 3 for r in [result, *result["batch"]]))
            pc, phone = result["profile"]
            self.assertTrue(all(phone["gpu_shared_slots"]))
            self.assertEqual(phone["gpu_ahb_windows"], sum(phone["gpu_shared_slots"]))
            self.assertEqual(phone["gpu_shared_rx"], pc["tcp_owned_tx"]+pc["tcp_borrowed_tx"])
            for stats in (pc, phone):
                self.assertGreater(stats["tcp_owned_tx"], 0)
                self.assertEqual(stats["gpu_shared_tx"], stats["tcp_owned_tx"])
                self.assertEqual(stats["kv_gpu_pages"]["live"], 0)

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires stage executable")
    def test_sharded_selection_and_live_capacity(self):
        from unittest.mock import patch

        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        fixture(self.path, dim=256, ffn=1024)
        dest = self.path.with_name("shards.gguf")
        quantize(Model(self.path), dest, "Q8_0", binary)
        args = argparse.Namespace(
            ranks=2, tensor=True, android=[], hub="127.0.0.1", context=16, thermal="auto",
            backends="cpu", profile=None, memory="64", hybrid=False, window=2, apk=False,
        )
        for mode in (None, "rank0", "pc"):
            args.vocab_shards = mode
            args.reduce_block = 512 if mode else None
            with patch("theta_model.runtime.stage_probe", return_value=dict(backend="cpu:theta", ns=1)):
                with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
                    if mode:
                        for rank, weights in enumerate(g.plan["weights"]):
                            head = next(t for t in weights if t["name"] == "output")
                            self.assertEqual(head["rows"], (2, 3)[rank])
                    waiting = [dict(input=g.tokens.encode("a"), count=1) for _ in range(2)]
                    delivered = []
                    def admit(capacity):
                        if waiting and len(waiting[0]["input"]) + 1 <= capacity:
                            return waiting.pop()
                        return None
                    row = g.generate(
                        "a", 8, admit=admit,
                        complete=lambda seq, result: delivered.append((seq, result["tokens"])),
                    )
                    self.assertFalse(waiting)
                    for r in row["profile"]:
                        self.assertEqual(r["kv_host_pages"]["live"], 0)
                        self.assertGreater(r["kv_host_pages"]["reused"], 0)
                        self.assertEqual(r["kv_host_pages"]["allocations"], r["layers"])
                    self.assertEqual(delivered, [(1, [4]), (2, [4]), (0, [4] * 8)])
                    self.assertEqual(row["tokens"], [4] * 8)
                    self.assertEqual(g.generate("a", 2, [("a", 2)])["tokens"], [4, 4])
                    # Simulate a prior hot rank without heating either device.
                    g.thermal.limited = [1]
                    args.prefill_chunk = 2
                    capped = g.generate("a", 2, [("a", 2)])
                    self.assertEqual(capped["thermal"]["effective"], 1)
                    self.assertTrue(capped["thermal"]["changed"])
                    self.assertTrue(all(r["effective_window"] == 1 for r in capped["profile"]))
                    self.assertEqual(capped["tokens"], [4, 4])
                    self.assertEqual(capped["batch"][0]["tokens"], [4, 4])
                    args.prefill_chunk = 1
                    mixed = g.generate("aaa", 1, [("a", 1), ("a", 1)])
                    self.assertEqual(mixed["thermal"]["effective"], 2)
                    self.assertEqual(mixed["tokens"], [4])
                    self.assertEqual([j["tokens"] for j in mixed["batch"]], [[4], [4]])
                    args.prefill_chunk = None

    def test_single_device_rejects_empty_serial(self):
        args = argparse.Namespace(android=[""], context=32, hub="127.0.0.1")
        with self.assertRaisesRegex(ValueError, "Empty Android serial"):
            Group(None, None, None, self.model, args)

    def test_probe_rejects_ambiguous_output(self):
        valid = b'{"backend":"vulkan:0","ns":7}\n'
        self.assertEqual(probe_result(valid + b"<GPU> driver line\n")["ns"], 7)
        with self.assertRaises(ValueError):
            probe_result(valid + valid)

    def test_network_measurement_changes_placement(self):
        profiles = [dict(gpu=False, ns=10, budget=1 << 24, network_ns=v) for v in [0, 0]]
        spec = self.model.spec(32)
        self.assertEqual(schedule(self.model, spec, profiles, False)[0], [0, 2, 4])
        profiles[1]["network_ns"] = 25
        self.assertEqual(schedule(self.model, spec, profiles, False)[0], [0, 3, 4])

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
                    if ranks == 3:
                        self.assertTrue(all(stage["direct"] for stage in g.ready))
                    if not hybrid:
                        jobs = g.generate("a", 2, [("aa", 1), ("a", 3)])
                        self.assertEqual([item["tokens"] for item in jobs["batch"]], [[4], [4] * 3])
                        args.window = 4
                        full = g.generate("a", 2, [("aa", 1), ("a", 3), ("aaa", 2)])
                        self.assertEqual(
                            [j["tokens"] for j in full["batch"]], [[4], [4] * 3, [4] * 2]
                        )
                        prefill = g.generate("aaaaa", 2)
                        self.assertEqual(prefill["tokens"], [4, 4])
                        waiting = [dict(input=g.tokens.encode("a"), count=1) for _ in range(3)]
                        live_four = g.generate(
                            "a", 2, admit=lambda _: waiting.pop() if waiting else None
                        )
                        self.assertEqual([j["tokens"] for j in live_four["batch"]], [[4]] * 3)
                        for row, prompts in (
                            (full, ["a", "aa", "a", "aaa"]),
                            (prefill, ["aaaaa"]),
                            (live_four, ["a"] * 4),
                        ):
                            self.assertEqual(row["profile"][0]["peak_lanes"], 4)
                            steps = sum(r["layers"] for r in row["profile"])
                            positions = sum(
                                len(g.tokens.encode(prompt)) + len(j["tokens"]) - 1
                                for prompt, j in zip(prompts, [row, *row["batch"]], strict=True)
                            )
                            self.assertEqual(steps, 4 * positions)
                            for profile in row["profile"]:
                                self.assertTrue(1 <= profile["peak_lanes"] <= 4)
                                self.assertGreater(profile["cpu_jobs"], 0)
                                self.assertEqual(profile["scheduled"], 2 * profile["layers"])
                        args.window = 2
                        args.speculate = True
                        speculative = g.generate("aaaa", 5)
                        self.assertEqual(speculative["tokens"], [4] * 5)
                        self.assertGreater(speculative["profile"][0]["accepted"], 0)
                        args.speculate = False
                        pending = [dict(input=g.tokens.encode("a"), count=2)]
                        live = g.generate(
                            "a", 6, admit=lambda _: pending.pop() if pending else None
                        )
                        self.assertEqual(live["batch"][0]["tokens"], [4, 4])
                        self.assertEqual(live["tokens"], [4] * 6)
                        with self.assertRaisesRegex(ValueError, "shared context"):
                            g.generate("a", 8, [("aa", 25)])
                    if hybrid:
                        g.jobs[0].kill()
                        g.jobs[0].wait()
                        with self.assertRaises((ValueError, OSError)):
                            g.generate("a", 3)
                        with self.assertRaisesRegex(ValueError, "Restart"):
                            g.generate("a", 3)

    def test_tensor_rejects_invalid_percent_and_fractional_heads(self):
        spec = self.model.spec(32)
        for percent in (0, 100, -1):
            with self.assertRaisesRegex(ValueError, "percentage"):
                tensor_layout(self.model, spec, percent)
        with self.assertRaisesRegex(ValueError, "whole KV heads"):
            tensor_layout(self.model, spec, 60)

    def test_cost_based_placement_and_layer_group_boundaries(self):
        fixture(self.path, dim=128, ffn=128)
        self.model = Model(self.path)
        spec = self.model.spec(32)
        profiles = [dict(gpu=False, budget=32 << 20, ns=ns, network_ns=0) for ns in (1, 8)]

        def plan(mode, **kwargs):
            with tempfile.TemporaryDirectory() as tmp:
                return stage_files(self.model, spec, profiles, False, Path(tmp), [],
                                   tensor=True, tensor_sync=mode, **kwargs)

        fast = plan("ffn")["tensor_layout"]
        self.assertGreater(fast["ffn_cuts"][0], spec["ffn"] // 2)
        self.assertEqual(plan("layers")["cuts"], [0, 3, 4])
        self.assertEqual(plan("adaptive")["cuts"], [0, 3, 4])
        profiles.reverse()
        self.assertEqual(plan("adaptive")["cuts"], [0, 1, 4])
        self.assertLess(plan("ffn")["tensor_layout"]["ffn_cuts"][0], spec["ffn"] // 2)
        profiles[0]["ns"] = profiles[1]["ns"] = 100
        self.assertTrue(plan("adaptive")["tensor"])
        profiles[1]["network_ns"] = 200
        self.assertFalse(plan("adaptive")["tensor"])
        with self.assertRaises(ValueError):
            plan("layers", tensor_percent=50)

    def test_tensor_auto_falls_back_at_sharded_budget(self):
        spec = self.model.spec(32)
        profiles = [dict(gpu=False, budget=32 << 20) for _ in range(2)]
        groups = tensor_parts(self.model, spec, profiles)
        for group, profile in zip(groups, profiles):
            weights = sum(stride(d["kind"], d["cols"]) * d["rows"] for _, _, _, d in group)
            kv = spec["kv"] // 2 * (spec["dim"] // spec["heads"])
            profile["budget"] = weights + 8 * spec["context"] * kv * spec["layers"]
        args = (self.model, spec, profiles, False, self.path.parent, [])
        with self.assertRaisesRegex(ValueError, "memory budget"):
            stage_files(*args, tensor=True, tensor_sync="ffn")
        plan = stage_files(*args, tensor=True, tensor_sync="auto")
        self.assertEqual(plan["tensor_layout"], tensor_layout(self.model, spec, 50))

    def test_tensor_rejects_incompatible_splits(self):
        profiles = [dict(gpu=False, budget=32 << 20) for _ in range(2)]
        spec = self.model.spec(32)
        with self.assertRaisesRegex(ValueError, "even KV"):
            tensor_parts(self.model, dict(spec, kv=1), profiles)
        profiles[1]["budget"] = 1
        with self.assertRaisesRegex(ValueError, "memory budget"):
            tensor_parts(self.model, spec, profiles)

    @unittest.skipUnless(os.getenv("THETA_STAGE_BIN"), "requires stage executable")
    def test_tensor_every_layer_sums_twice_per_position(self):
        fixture(self.path, dim=64, ffn=1024)
        binary = Path(os.environ["THETA_STAGE_BIN"]).resolve()
        args = argparse.Namespace(
            android=[],
            ranks=2,
            apk=False,
            tensor=True,
            hub="127.0.0.1",
            context=32,
            backends="cpu",
            profile=None,
            memory="32",
            hybrid=False,
            window=2,
        )
        dest = self.path.with_name("tensor.gguf")
        quantize(Model(self.path), dest, "Q4_K_M", binary)
        with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
            for weights in g.plan["weights"]:
                matrices = {t["name"]: t for t in weights}
                for layer in range(4):
                    self.assertEqual(matrices[f"blk.{layer}.attn_q"]["rows"], 32)
                    self.assertEqual(matrices[f"blk.{layer}.attn_output"]["cols"], 32)
                    self.assertEqual(matrices[f"blk.{layer}.ffn_down"]["cols"], 512)
            for _ in range(2):
                row = g.generate("a", 3)
                self.assertEqual(row["tokens"], [4, 4, 4])
                for r in row["profile"]:
                    self.assertEqual(r["layers"], 4 * (len(row["input_ids"]) + 2))
                    self.assertEqual(r["all_reduce"], 2 * r["layers"])

            paired = g.generate("a", 2, [("aa", 3)])
            self.assertEqual(paired["batch"][0]["tokens"], [4] * 3)
            for profile in paired["profile"]:
                self.assertGreater(profile["scheduled"], 0)
                self.assertEqual(profile["scheduled"], profile["all_reduce"])
            g.ready[1].pop("paired")
            serial = g.generate("a", 2, [("aa", 3)])
            self.assertEqual(serial["tokens"], paired["tokens"])
            self.assertEqual(serial["batch"], paired["batch"])
            self.assertEqual(serial["profile"][0]["scheduled"], 0)
            g.ready[1]["paired"] = True
            args.window = 4
            g.ready[1].pop("dag_window")
            with self.assertRaisesRegex(ValueError, "DAG"):
                g.generate("a", 1)
            g.ready[1]["dag_window"] = 4
            batch = [("aa", 1), ("a", 3), ("aaa", 2)]
            four = g.generate("a", 2, batch)
            for profile in four["profile"]:
                self.assertEqual(profile["peak_lanes"], 4)
                self.assertEqual(profile["scheduled"], profile["all_reduce"])
            args.window = 1
            reference = g.generate("a", 2, batch)
            self.assertEqual(four["tokens"], reference["tokens"])
            self.assertEqual(four["batch"], reference["batch"])
            args.window = 2
            args.trace_position = 1
            with self.assertRaisesRegex(ValueError, "window"):
                g.generate("a", 3)
            args.window = 1
            traced = g.generate("a", 3)
            self.assertEqual(traced["tokens"], row["tokens"])
            self.assertLessEqual(traced["interval_s"]["p50"], traced["interval_s"]["p99"])
            self.assertGreater(traced["stage_first_token_ns"], 0)
            self.assertGreater(traced["stage_decode_ns"], 0)
            path = critical_path(traced["profile"])
            self.assertGreater(path["service_ns"], 0)
            self.assertNotIn("receive_wait", [x["op"] for x in path["path"]])
            for profile in traced["profile"]:
                self.assertGreater(profile["prefill_ns"], 0)
                self.assertGreater(profile["first_sync_ns"], 0)
                trace = profile["trace"]
                self.assertEqual(trace["dropped"], 0)
                for op in ("send", "receive_wait", "reduce"):
                    events = [e for e in trace["events"] if e["op"] == op]
                    self.assertEqual(
                        [e["layer"] for e in events], [l for l in range(4) for _ in range(2)]
                    )
                    if op != "reduce":
                        self.assertTrue(all(e["bytes"] == 256 for e in events))

                    if op == "receive_wait":
                        for event in events:
                            first, last = event["receive_offsets_ns"]
                            self.assertLessEqual(first, last)
                            self.assertLessEqual(last, event["duration_ns"])
            traced["profile"][1]["trace"]["dropped"] = 1
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                critical_path(traced["profile"])

        args.tensor_percent = 75
        fixture(self.path, dim=128, ffn=1536)
        dest = self.path.with_name("asymmetric.gguf")
        quantize(Model(self.path), dest, "Q4_K_M", binary)
        with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
            self.assertEqual(g.plan["tensor_layout"]["kv_cut"], 3)
            for i, weights in enumerate(g.plan["weights"]):
                matrices = {t["name"]: t for t in weights}
                for layer in range(4):
                    width = [1024, 1280][layer % 2]
                    self.assertEqual(matrices[f"blk.{layer}.attn_q"]["rows"], (96, 32)[i])
                    self.assertEqual(
                        matrices[f"blk.{layer}.ffn_down"]["cols"], (width, 1536 - width)[i]
                    )
            self.assertEqual(g.generate("a", 3)["tokens"], [4, 4, 4])

        args.ffn_blocks = 5
        with Group(Path(__file__).resolve().parents[1], binary, None, Model(dest), args) as g:
            self.assertEqual(g.plan["tensor_layout"], {"kv_cut": 3, "ffn_cuts": [1280] * 4})
            groups = tensor_parts(Model(dest), g.spec, g.profiles, g.plan["tensor_layout"])
            for rank, group in enumerate(groups):
                shard = ((0, 1280), (1280, 1536))[rank]
                for name, rows, cols, _ in group:
                    if name.endswith(("ffn_gate.weight", "ffn_up.weight")):
                        self.assertEqual(tuple(rows), shard)
                    if name.endswith("ffn_down.weight"):
                        self.assertEqual(tuple(cols), shard)
            self.assertEqual(g.generate("a", 3)["tokens"], [4, 4, 4])
        for invalid in (0, 6, -1, True):
            with self.assertRaisesRegex(ValueError, "FFN split"):
                tensor_layout(Model(dest), g.spec, 75, invalid)
