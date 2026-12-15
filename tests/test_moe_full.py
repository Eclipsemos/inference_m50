"""Exercise the streaming graph exporter and first-layer gate comparison."""

import json
import tempfile
from pathlib import Path
import unittest

import numpy as np

from conversion.build_moe_full import verify
from conversion.astra_head import quantize4
from conversion.link_moe_full import options
from conversion.check_moe_router import attention, routing
from conversion.moe_full import expand, half, name_at, quantize8, write_tensor

try:
    import onnx
except ImportError:
    onnx = None


class WeightTests(unittest.TestCase):
    def test_head4_groups(self):
        w = np.random.default_rng(3).normal(size=(17, 128)).astype("f2")
        w[0] = 0
        gamma = np.linspace(0.1, 1.0, 128, dtype="f2")
        q, s = quantize4(w, gamma, chunk=7)
        self.assertEqual(q.shape, (2, 64, 17))
        self.assertEqual(s.shape, (2, 1, 17))
        self.assertTrue(np.all((q >= -8) & (q <= 7)))
        self.assertTrue(np.all(np.isfinite(s) & (s > 0)))
        self.assertTrue(np.all(q[:, :, 0] == 0))
        q2, s2 = quantize4(w, gamma)
        np.testing.assert_array_equal(q2, q)
        np.testing.assert_array_equal(s2, s)
        with self.assertRaises(ValueError):
            quantize4(w, np.zeros_like(gamma))

    def test_linker_options_match_phase(self):
        opts = "{'target': 'xh2', 'output_name': 'decode'}"
        log = f'Running 1/1 command:  hmcc-link --model-build-option="{opts}" --model-kernel decode'
        self.assertEqual(options(log, "decode"), opts)
        with self.assertRaises(ValueError):
            options(log, "prefill")
        with self.assertRaises(ValueError):
            options(log.replace("xh2", "other"), "decode")

    def test_causal_attention(self):
        class Norms:
            def read(self, name):
                width = 128 if "self_attn" in name else 2048
                return np.full(width, 0x3F80, dtype=np.uint16)

        def matrix(name):
            key = name.split(".")[-1]
            shape = {
                "q_proj": (4096, 2048),
                "k_proj": (512, 2048),
                "v_proj": (512, 2048),
                "o_proj": (2048, 4096),
            }[key]
            return np.eye(*shape, dtype=np.float32)

        a = np.arange(3 * 2048, dtype=np.float32).reshape(3, 2048) / 2048
        b = a.copy()
        b[2] *= -1
        ref = attention(Norms(), a, 0, matrix)[1]
        out = attention(Norms(), b, 0, matrix)[1]
        self.assertEqual(ref.shape, (3, 2048))
        np.testing.assert_array_equal(ref[:2], out[:2])
        self.assertFalse(np.array_equal(ref[2], out[2]))

    def test_rounding(self):
        a = np.array([0, 0x3F80, 0xC000, 0x3E80], dtype=np.uint16)
        np.testing.assert_array_equal(half(a), [0, 1, -2, 0.25])
        w = np.linspace(-1, 2, 128 * 8, dtype=np.float16).reshape(8, 128)
        w[0] = 0
        q, s = quantize8(w)
        self.assertEqual(q.shape, (2, 64, 8))
        self.assertEqual(s.shape, (2, 1, 8))
        self.assertEqual(q.dtype, np.int8)
        self.assertTrue((s > 0).all())
        out = (q.astype(np.float32) * s).reshape(-1, 8).T
        np.testing.assert_allclose(out, w, atol=0.0085)

    def test_experts(self):
        a = np.arange(10, dtype=np.float32).reshape(-1, 1)
        w = a.copy()
        w[0] = 11
        result = routing(a, w, np.ones((2, 1)))
        self.assertEqual(
            (result["top1"], result["exact_set"], result["matched_experts"]), (0, 0, 14)
        )
        self.assertEqual(routing(a, a, np.ones((2, 1)))["exact_set"], 2)

    def test_names(self):
        self.assertEqual(
            name_at("model.layers.0.mlp.gate", 47), "model.layers.47.mlp.gate"
        )
        self.assertEqual(
            name_at("model_layers_0_self_attn_vcache_input", 47),
            "model_layers_47_self_attn_vcache_input",
        )
        self.assertEqual(name_at("val_0", 47), "val_0")

    def test_graph_signature(self):
        info = dict(
            target="xh2",
            core_num=2,
            custom_msg=json.dumps(
                dict(ndevice=1, llm_batch=1, context_length=16384, is_prefill=False)
            ),
        )
        inputs = [
            dict(name="input_1", shape=[1, 1, 2048]),
            dict(name="valid_length"),
            dict(name="current_length"),
        ]
        for k in "kv":
            for i in range(48):
                inputs.append(
                    dict(
                        name=f"model_layers_{i}_self_attn_{k}cache_input",
                        shape=[1, 4, 16384, 128],
                        dtype="INT8",
                    )
                )
        result = dict(info=info, input=inputs, output=[dict(shape=[1, 1, 151936])])
        verify(result, "decode", 16384)
        with self.assertRaises(ValueError):
            verify(result, "decode", 16384, batch=4)
        inputs[0]["shape"] = [1, 256, 2048]
        info["custom_msg"] = json.dumps(
            dict(ndevice=1, llm_batch=1, context_length=16384, is_prefill=True)
        )
        verify(result, "prefill", 16384, batch=4)
        info["custom_msg"] = json.dumps(
            dict(ndevice=1, llm_batch=4, context_length=16384, is_prefill=False)
        )
        inputs[0]["shape"] = [4, 1, 2048]
        result["output"][0]["shape"] = [4, 1, 151936]
        for lane in range(1, 4):
            inputs.extend(
                dict(p, name=f"{p['name']}_batch{lane}") for p in inputs[1:99]
            )
        verify(result, "decode", 16384, batch=4)
        inputs[-1]["dtype"] = "INT16"
        with self.assertRaises(ValueError):
            verify(result, "decode", 16384, batch=4)
        inputs[-1]["dtype"] = "INT8"
        inputs[-1]["name"] = inputs[-2]["name"]
        with self.assertRaises(ValueError):
            verify(result, "decode", 16384, batch=4)


@unittest.skipUnless(onnx, "Requires ONNX")
class GraphTests(unittest.TestCase):
    def test_external(self):
        with tempfile.TemporaryDirectory() as root:
            a = np.arange(128, dtype=np.float16).reshape(4, 32).T
            with (Path(root) / "weights.data").open("wb") as f:
                f.write(b"X")
                t = write_tensor(f, "w", a)
            self.assertEqual(t.external_data[1].value, "64")
            np.testing.assert_array_equal(
                onnx.numpy_helper.to_array(t, base_dir=root), a
            )

    def test_residuals(self):
        h = onnx.helper

        def node(op, inputs, name):
            return h.make_node(op, inputs, [name], name=name)

        def value(name):
            return h.make_tensor_value_info(
                name, onnx.TensorProto.FLOAT16, [1, 1, 1024]
            )

        nodes = [
            node("RMSNorm", ["input_1"], "norm"),
            node("Linear", ["norm", "model.layers.0.mlp.gate.qweight"], "route"),
            node("MoeBlock", ["norm", "route"], "moe"),
            node("Add", ["input_1", "moe"], "res"),
            node("RMSNorm", ["res"], "tail"),
            node("Linear", ["tail", "lm_head.qweight"], "logits"),
        ]
        names = [
            "input_1",
            "valid_length",
            "current_length",
            "model_layers_0_k",
            "model_layers_0_v",
        ]
        m = h.make_model(
            h.make_graph(nodes, "test", list(map(value, names)), [value("logits")])
        )
        m.graph.node[-1].attribute.append(h.make_attribute("hmfp_weight_man_bit", 8))
        expand(m, 48, 151936, head_bits=4)
        g = m.graph
        self.assertEqual(g.node[-1].attribute[0].i, 4)
        self.assertEqual(len(g.input), 99)
        self.assertEqual(g.node[-2].input[0], "l47_res")
        self.assertEqual(g.node[4].input[0], "l0_res")
        self.assertEqual(g.node[7].input[0], "l0_res")
        self.assertEqual(g.node[5].input[1], "model.layers.1.mlp.gate.qweight")
        self.assertEqual(g.output[0].type.tensor_type.shape.dim[-1].dim_value, 151936)
