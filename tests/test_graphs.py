"""CPU-only regression tests for the Qwen3.5 XH2 graph checks."""

import json
import unittest

from conversion.check_graphs import check_graph, check_pair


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
                    "stride": [1024 * context, 512 * context, 512, 2],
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


class GraphChecks(unittest.TestCase):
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
