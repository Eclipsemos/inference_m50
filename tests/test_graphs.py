"""CPU-only regression tests for the Qwen3.5 XH2 graph checks."""

import json
import unittest

from conversion.check_graphs import check_graph, check_kv, check_pair
from conversion.workflow import configure


def graph(phase, blocks=6, context=32768, batch=1):
    prefill = phase == "prefill"
    inputs = [{"name": "input_1", "shape": [batch, 256 if prefill else 1, 1024]}]
    for i in range(blocks):
        for kind in ("k", "v"):
            inputs.append(
                {
                    "name": f"model_layers_{i}_self_attn_{kind}cache_input",
                    "shape": [1, 2, context, 256],
                    "dtype": "INT16",
                    "stride": [1024 * context, 512 * context]
                    + ([2, 2 * context] if kind == "k" else [512, 2]),
                    "block_layout": [1, 1, 128, 1] if kind == "k" else [1, 1, 1, 128],
                }
            )
    for i in range(3 * blocks):
        for k in "qkv":
            inputs.append(
                {
                    "name": f"past_conv_cache_{k}_{i}",
                    "shape": [1, 2048, 4],
                    "dtype": "FLOAT16",
                    "stride": [16384, 2, 4096],
                }
            )
        inputs.append(
            {
                "name": f"past_recurrent_state_{i}",
                "shape": [1, 16, 128, 128],
                "dtype": "FLOAT16",
                "stride": [524288, 32768, 256, 2],
            }
        )
    return {
        "input": inputs,
        "output": [{"name": "logits", "shape": [batch, 1, 248320]}],
        "info": {
            "name": f"qwen3.5-0.8b_{phase}",
            "target": "xh2",
            "core_num": 2,
            "custom_msg": json.dumps(
                {
                    "ndevice": 1,
                    "llm_batch": batch,
                    "context_length": context,
                    "prefill_length": 256 if prefill else None,
                    "is_prefill": prefill,
                }
            ),
        },
    }


class WorkflowChecks(unittest.TestCase):
    def test_matched_attention_exports(self):
        model = {
            "model_name": "qwen3_5_0_8b",
            "only_first_block": False,
            "use_cache": True,
            "quant_scheme": {"quant_type": "w8a16h1_sefp"},
        }
        source = {"export": {"model": model}}
        trial = configure(source, first_block=True, kv_bits=8)
        control = configure(source, first_block=True, kv_bits=16)
        attention = trial["export"]["model"]["flash_attention"]
        self.assertEqual(
            attention,
            dict(enable=True, q_bits=16, k_bits=8, v_bits=8, s_bits=16, p_bits=8),
        )
        attention.update(k_bits=16, v_bits=16)
        self.assertEqual(trial, control)
        self.assertTrue(control["export"]["model"]["only_first_block"])
        self.assertFalse(model["only_first_block"])
        self.assertNotIn("flash_attention", model)
        self.assertEqual(configure(source), source)


class GraphChecks(unittest.TestCase):
    def test_int8_kv(self):
        pair = [graph(phase) for phase in ("prefill", "decode")]
        for g in pair:
            for t in g["input"][1:13]:
                t["dtype"] = "INT8"
                t["stride"] = [v // 2 for v in t["stride"]]
                t["block_layout"] = [256 if v == 128 else v for v in t["block_layout"]]
        self.assertEqual(check_pair(*pair, 32768, 6, kv_bits=8), 192 << 20)
        with self.assertRaisesRegex(ValueError, "expected INT16"):
            check_pair(*pair, 32768, 6)
        pair[1]["input"][2]["stride"][2] = 512
        with self.assertRaisesRegex(ValueError, "vcache_input stride"):
            check_pair(*pair, 32768, 6, kv_bits=8)

    def test_kv_size_and_layout(self):
        prefill = graph("prefill")
        self.assertEqual(check_kv(prefill, 32768, 6, 16), 384 << 20)
        prefill["mem_usage"] = {"inout": [0, 1]}
        with self.assertRaisesRegex(ValueError, "kcache_input bytes"):
            check_kv(prefill, 32768, 6, 16)
        prefill["input"][1]["block_layout"] = [1, 1, 256, 1]
        with self.assertRaisesRegex(ValueError, "kcache_input layout"):
            check_kv(prefill, 32768, 6, 16)

    def test_token_major_flash_keys(self):
        pair = [graph(phase) for phase in ("prefill", "decode")]
        for g in pair:
            for i in range(1, 13, 2):
                for key in ("stride", "block_layout"):
                    g["input"][i][key] = g["input"][i + 1][key].copy()
        self.assertEqual(check_pair(*pair, 32768, 6), 384 << 20)
        with self.assertRaisesRegex(ValueError, "kcache_input"):
            check_pair(pair[0], graph("decode"), 32768, 6)
        pair[1]["input"][1] = graph("decode")["input"][1]
        with self.assertRaisesRegex(ValueError, "uniform K layout"):
            check_pair(*pair, 32768, 6)

    def test_context_variants(self):
        for ctx in (32768, 262144):
            check_pair(
                graph("prefill", context=ctx), graph("decode", context=ctx), ctx, 6
            )

    def test_wrong_metadata(self):
        with self.assertRaisesRegex(ValueError, "context"):
            check_pair(graph("prefill"), graph("decode", context=262144), 32768, 6)

    def test_kv_shape_and_dtype(self):
        for field, value in (("shape", [1, 2, 262144, 256]), ("dtype", "INT8")):
            decode = graph("decode")
            decode["input"][1][field] = value
            with self.assertRaisesRegex(ValueError, "kcache"):
                check_pair(graph("prefill"), decode, 32768, 6)

    def test_incompatible_state_layout(self):
        decode = graph("decode")
        decode["input"][-1]["stride"][-1] = 4
        with self.assertRaisesRegex(ValueError, "past_recurrent_state"):
            check_pair(graph("prefill"), decode, 32768, 6)

    def test_missing_convolution_state(self):
        decode = graph("decode")
        del decode["input"][-2]
        with self.assertRaisesRegex(ValueError, "split conv inputs"):
            check_pair(graph("prefill"), decode, 32768, 6)

    def test_first_block_cannot_pass_as_full(self):
        prefill, decode = graph("prefill", 1), graph("decode", 1)
        check_pair(prefill, decode, 32768, 1)
        with self.assertRaisesRegex(ValueError, "KV inputs"):
            check_pair(prefill, decode, 32768, 6)

    def test_batch_probe_requires_actual_lanes(self):
        decode = graph("decode", batch=2)
        check_graph(decode, "decode", 32768, 6, batch=2)
        decode["input"][0]["shape"][0] = 1
        with self.assertRaisesRegex(ValueError, "input_1"):
            check_graph(decode, "decode", 32768, 6, batch=2)


if __name__ == "__main__":
    unittest.main()
