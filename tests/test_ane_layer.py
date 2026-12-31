"""Validate the stateful Core ML package without collecting timings."""

import argparse
import importlib.util
import json
import platform
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_native_model import fixture
from theta_model.ane_bundle import package_digest, prepare
from theta_model.ane_layer import convert_layer
from theta_model.gguf import Model
from theta_model.plan import stage_files


@unittest.skipUnless(importlib.util.find_spec("coremltools"), "requires coremltools")
class StatefulLayer(unittest.TestCase):
    def test_export_declares_two_fp16_kv_states_and_fp32_activations(self):
        import coremltools as ct

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "model.gguf"
            fixture(path, dim=64, ffn=96, context=8, heads=4, layers=2)
            output = root / "bundle"
            args = argparse.Namespace(context=8, memory=128, layer=[0], output=output,
                                      full_layer=True, state_sequences=2)
            # The exporter can build the model specification without a native Core ML runtime.
            with patch("theta_model.ane_bundle.platform") as host:
                host.system.return_value = "Darwin"
                host.machine.return_value = "arm64"
                prepare(Model(path), args)
            manifest = json.loads((output / "manifest.json").read_bytes())
            model_path = output / "0.mlpackage"
            self.assertEqual(manifest["packages"]["0"], package_digest(model_path))
            self.assertEqual((manifest["version"], manifest["context"], manifest["state_sequences"]),
                             (3, 8, 2))
            desc = ct.models.MLModel(str(model_path), skip_model_load=True).get_spec().description
            state = {f.name: f.type.stateType.arrayType for f in desc.state}
            self.assertEqual(set(state), {"keys", "values"})
            self.assertTrue(all(list(t.shape) == [4, 8, 16] and t.dataType == t.FLOAT16
                                for t in state.values()))
            features = {f.name: f.type.multiArrayType for f in desc.input}
            self.assertEqual(set(features), {"hidden", "position"})
            self.assertEqual(features["position"].dataType, features["position"].INT32)
            self.assertEqual(features["hidden"].dataType, features["hidden"].FLOAT32)
            self.assertEqual([f.name for f in desc.output], ["result"])

    def test_tensor_bundles_match_distinct_staged_rank_weights(self):
        import coremltools as ct

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "model.gguf"
            fixture(path, dim=64, ffn=96, context=8, heads=4, layers=2)
            model = Model(path)
            profiles = [dict(gpu=True, budget=128 << 20, ns=1, network_ns=0)] * 2
            plan = stage_files(model, model.spec(8), profiles, False, root, ["", ""],
                               tensor=True, tensor_percent=25)
            self.assertNotEqual(*plan["hashes"])
            for rank, shard in enumerate((24, 72)):
                output = root / f"rank{rank}"
                args = argparse.Namespace(context=8, memory=128, layer=[0], output=output,
                                          tensor_rank=rank, tensor_percent=25)
                # Conversion and package inspection do not require a native Core ML runtime.
                with patch("theta_model.ane_bundle.platform") as host:
                    host.system.return_value = "Darwin"
                    host.machine.return_value = "arm64"
                    prepare(model, args)
                manifest = json.loads((output / "manifest.json").read_bytes())
                self.assertEqual((manifest["version"], manifest["tensor"], manifest["rank"]),
                                 (2, True, rank))
                self.assertEqual(manifest["weights"], plan["hashes"][rank])
                self.assertEqual(manifest["bytes"], shard * 64 * 3 * 4)
                package = output / "0.mlpackage"
                self.assertEqual(manifest["packages"]["0"], package_digest(package))
                desc = ct.models.MLModel(str(package), skip_model_load=True).get_spec().description
                self.assertEqual(list(desc.input[0].type.multiArrayType.shape), [1, 64])
                self.assertEqual(list(desc.output[0].type.multiArrayType.shape), [1, 64])
                self.assertEqual(len(desc.state), 0)

    @unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64",
                         "requires native Core ML on Apple Silicon")
    def test_interleaved_states_match_independent_grouped_query_reference(self):
        import coremltools as ct
        import numpy as np

        spec = dict(dim=64, heads=4, kv=2, ffn=96, context=8, eps=1e-5, base=10000)
        rng = np.random.default_rng(984)
        shapes = dict(attn_q=(64, 64), attn_k=(32, 64), attn_v=(32, 64), attn_output=(64, 64),
                      ffn_gate=(96, 64), ffn_up=(96, 64), ffn_down=(64, 96))
        weights = {name: rng.normal(0, .09, size=shape).astype(np.float32)
                   for name, shape in shapes.items()}
        weights["attn_norm"] = weights["ffn_norm"] = np.ones((1, 64), np.float32)

        def reference(row, pos, history):
            def norm(values):
                return values / np.sqrt(np.mean(values ** 2) + spec["eps"])

            def rotate(values):
                pair = values.reshape(-1, 8, 2)
                angle = pos * spec["base"] ** (-np.arange(0, 16, 2) / 16)
                complex_values = (pair[..., 0] + 1j * pair[..., 1]) * np.exp(1j * angle)
                return np.stack((complex_values.real, complex_values.imag), axis=-1).reshape(-1, 16)

            h = norm(row)
            query = rotate(h @ weights["attn_q"].T)
            history.append((rotate(h @ weights["attn_k"].T),
                            (h @ weights["attn_v"].T).reshape(2, 16)))
            keys, values = map(np.stack, zip(*history))
            attention = []
            for head, q in enumerate(query):
                logits = keys[:, head // 2] @ q / 4
                probabilities = np.exp(logits - logits.max())
                attention.append((probabilities / probabilities.sum()) @ values[:, head // 2])
            residual = row + np.concatenate(attention) @ weights["attn_output"].T
            g = norm(residual) @ weights["ffn_gate"].T
            up = norm(residual) @ weights["ffn_up"].T
            return residual + ((g / (1 + np.exp(-g))) * up) @ weights["ffn_down"].T

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layer.mlpackage"
            convert_layer(spec, weights).save(str(path))
            model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
            states = [model.make_state(), model.make_state()]
            histories = [[], []]
            for pos in range(3):
                for sequence in range(2):
                    row = rng.normal(size=64).astype(np.float32)
                    result = model.predict({"hidden": row[None], "position": np.array([pos], np.int32)},
                                           state=states[sequence])
                    np.testing.assert_allclose(result["result"][0],
                                               reference(row, pos, histories[sequence]),
                                               atol=.02, rtol=.02)
