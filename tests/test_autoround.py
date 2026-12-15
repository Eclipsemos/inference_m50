"""Exercise both packing axes, scale signs, overrides and shard boundaries."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from conversion.autoround import Checkpoint, Linear, expected


def example(spec):
    rng = np.random.default_rng(5)
    n, m, bits = spec.inputs, spec.outputs, spec.bits
    zero = 1 << (bits - 1)
    unsigned = rng.integers(0, 2 * zero, (n, m), dtype=np.uint8)
    unsigned[:2] = [[0], [2 * zero - 1]]
    if bits == 4:
        raw = unsigned[::2] | (unsigned[1::2] << 4)
    else:
        raw = unsigned
    weights = raw.T.copy().view("<i4").T.copy()
    packed_zero = int.from_bytes(bytes([0x77 if bits == 4 else 0x7F]) * 4, "little")
    zeros = np.full((n // spec.group, m * bits // 32), packed_zero, dtype="<i4")
    scales = rng.uniform(-0.05, 0.05, (n // spec.group, m)).astype("<f2")
    return dict(qweight=weights, qzeros=zeros, scales=scales), unsigned.T.astype(
        "i2"
    ) - zero


def config():
    return dict(
        model_type="qwen3_moe",
        tie_word_embeddings=False,
        num_hidden_layers=1,
        num_experts=1,
        vocab_size=32,
        hidden_size=128,
        moe_intermediate_size=128,
        head_dim=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        quantization_config=dict(
            quant_method="auto-round",
            packing_format="auto_round:auto_gptq",
            data_type="int",
            sym=True,
            bits=4,
            group_size=64,
            extra_config={
                "model.layers.0.self_attn." + k + "_proj": dict(bits=8, group_size=128)
                for k in ("q", "k", "v", "qkv")
            },
        ),
    )


class AutoRound(unittest.TestCase):
    def test_unpack(self):
        for bits, group in ((4, 64), (4, 128), (8, 128)):
            with self.subTest(bits=bits, group=group):
                spec = Linear(256, 16, bits, group)
                tensors, expected_codes = example(spec)
                codes, weight = spec.weights(tensors)
                np.testing.assert_array_equal(codes, expected_codes)
                ref = expected_codes * tensors["scales"].T.repeat(group, axis=1).astype(
                    "f4"
                )
                np.testing.assert_array_equal(weight, ref.astype("<f2"))
                self.assertEqual(weight.dtype, np.float16)
                tensors["qzeros"][0, 0] ^= 1
                with self.assertRaisesRegex(ValueError, "zero points"):
                    spec.unpack(tensors)

    def test_reject_other_layouts(self):
        c = config()
        q = c["quantization_config"]
        q["extra_config"]["model.layers.0.self_attn.q_proj"]["bits"] = 4
        with self.assertRaisesRegex(ValueError, "QKV"):
            expected(c)
        q["sym"] = False
        with self.assertRaisesRegex(ValueError, "symmetric"):
            expected(c)

    def test_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = config()
            shapes, layers = expected(c)
            name = "model.layers.0.self_attn.k_proj"
            self.assertEqual(layers[name], Linear(128, 64, 8, 128))
            data, ref = example(layers[name])
            header, raw = {}, bytearray()
            for key, (dtype, shape) in shapes.items():
                start = len(raw)
                if key.startswith(name + "."):
                    raw.extend(data[key.split(".")[-1]].tobytes())
                else:
                    raw.extend(
                        bytes(int(np.prod(shape)) * (4 if dtype == "I32" else 2))
                    )
                header[key] = dict(
                    dtype=dtype, shape=shape, data_offsets=[start, len(raw)]
                )
            path = root / "test.safetensors"
            index = dict(
                metadata=dict(total_size=len(raw)),
                weight_map=dict.fromkeys(shapes, path.name),
            )
            (root / "config.json").write_text(json.dumps(c))
            (root / "model.safetensors.index.json").write_text(json.dumps(index))
            meta = json.dumps(header).encode()
            path.write_bytes(len(meta).to_bytes(8, "little") + meta + raw)
            ckpt = Checkpoint(root)
            np.testing.assert_array_equal(
                ckpt.layers[name].unpack(ckpt.packed(name))[0], ref
            )
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "length"):
                Checkpoint(root)
