"""Synthetic GGUF packing tests. Run via unittest discover -s tests."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

from conversion import pack_gguf as gg
from inference.hmm_weights import map_weights
from inference.houmo_gguf import _directory
from test_hmm import graph, multi, tensor


def model(phase, context=64, devices=1, mtp=False, flash=2, cache_type=4098):
    def matrix(name, width):
        t = tensor()
        t[2] = name
        t[3] = struct.pack("<IQQQ", 3, 1, 1, width)
        t[5] = struct.pack("<IQQQ", 3, 2 * width, 2 * width, 2)
        t[6] = struct.pack("<IQQQ", 3, 1, 1, 1)
        return t

    msg = dict(context_length=context, ndevice=devices, is_prefill=phase == "prefill")
    if flash is not None:
        msg["flash_attention"] = flash
    inputs = [matrix("next_token_embedding" if mtp else "input_1", 8)]
    for axis in ("key", "value"):
        cache = tensor(dtype=cache_type)
        cache[2] = (
            f"past_{axis}_cache"
            if mtp
            else f"model_layers_0_self_attn_{axis[0]}cache_input"
        )
        cache[3] = struct.pack("<I4Q", 4, 1, 1, context, 8)
        cache[5] = struct.pack("<I4Q", 4, context * 16, context * 16, 16, 2)
        cache[6] = struct.pack("<I4Q", 4, 1, 1, 1, 1)
        inputs.append(cache)
    outputs = [matrix("logits", 6)]
    child = graph(
        name="qwen_" + phase,
        inputs=inputs,
        outputs=outputs,
        attrs={"version": "v1.5.0", "custom_msg": json.dumps(msg)},
    )
    if devices == 1:
        return child
    return multi(model=child, phase=phase, inputs=inputs, outputs=outputs)


class GGUFTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.hf = Path(directory.name)
        self.cfg = dict(
            model_type="qwen3_moe",
            hidden_size=8,
            vocab_size=6,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            max_position_embeddings=256,
            head_dim=8,
            rms_norm_eps=1e-6,
            rope_theta=10000,
            intermediate_size=16,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
        )
        self.write("config", self.cfg)
        self.write(
            "tokenizer",
            dict(
                model=dict(type="BPE", vocab={"a": 0, "b": 1}, merges=[["a", "b"]]),
                added_tokens=[dict(id=2, content="<|end|>", special=False)],
            ),
        )
        self.write(
            "tokenizer_config",
            dict(
                eos_token="<|end|>",
                pad_token="<pad>",
                added_tokens_decoder={
                    "3": dict(content="<pad>", special=True),
                    "4": dict(content="<think>", special=False),
                },
            ),
        )
        self.write("unrelated", {"test": 1})
        (self.hf / "chat_template.jinja").write_bytes("中文".encode())
        self.pre = self.hf / "pre.hmm"
        self.dec = self.hf / "dec.hmm"
        self.pre.write_bytes(model("prefill"))
        self.dec.write_bytes(model("decode"))
        self.emb = self.hf / "embedding.bin"
        self.emb.write_bytes(struct.pack("<4I", 2, 6, 8, 1) + bytes(96))
        self.out = self.hf / "model.gguf"

    def write(self, name, values):
        (self.hf / (name + ".json")).write_text(json.dumps(values), encoding="utf8")

    def build(self, **kwargs):
        return gg.pack(
            self.hf,
            self.pre,
            self.dec,
            self.emb,
            self.out,
            timestamp="2026-01-02 03:04:05",
            **kwargs,
        )

    def test_roundtrip(self):
        self.build(strip=True)
        data = self.out.read_bytes()
        info, files = _directory(data)
        self.assertEqual(info["context_length"], 64)
        self.assertEqual(info["name"], "qwen_decode")
        self.assertNotIn("unrelated.json", files)
        self.assertTrue(all(o % 32 == 0 for o, s in files.values()))
        for key in ("config.json", "tokenizer.json", "chat_template.jinja"):
            pos, size = files[key]
            self.assertEqual(data[pos : pos + size], (self.hf / key).read_bytes())
        self.assertEqual(map_weights(self.out)["summary"]["external_headers"], 1)
        with self.assertRaises(FileExistsError):
            self.build()
        self.out.unlink()
        self.build(strip=True)
        self.assertEqual(self.out.read_bytes(), data)

    def test_token_types(self):
        fields = gg._tokenizer(self.hf, self.cfg, {}, "qwen3moe")
        self.assertEqual(fields["tokenizer.ggml.token_type"][1][1], [1, 1, 3, 3, 4, 5])
        self.assertEqual(fields["tokenizer.ggml.tokens"][1][1][-1], "[PAD5]")
        self.assertEqual(fields["tokenizer.ggml.merges"][1][1], ["a b"])
        self.assertEqual(fields["tokenizer.ggml.eos_token_id"], (gg.U32, 2))
        self.assertEqual(fields["tokenizer.chat_template"], (gg.STRING, "中文"))

    def test_multi(self):
        self.pre.write_bytes(model("prefill", devices=2))
        self.dec.write_bytes(model("decode", devices=2))
        self.assertEqual(self.build(strip=True)["device_num"], 2)
        self.assertEqual(len(map_weights(self.out)["models"]), 2)
        with self.assertRaisesRegex(ValueError, "single-device"):
            _directory(self.out.read_bytes())

    def test_mtp(self):
        pre = self.hf / "pre_mtp.hmm"
        dec = self.hf / "dec_mtp.hmm"
        pre.write_bytes(model("prefill", mtp=True))
        dec.write_bytes(model("decode", mtp=True))
        with self.assertRaisesRegex(ValueError, "both MTP"):
            self.build(prefill_mtp=pre)
        self.build(prefill_mtp=pre, decoder_mtp=dec, strip=True)
        self.assertEqual(
            map_weights(self.out, mtp=True)["summary"]["external_headers"], 1
        )

    def test_reject_incompatible(self):
        self.write("config", dict(self.cfg, num_hidden_layers=48))
        with self.assertRaisesRegex(ValueError, "cache count"):
            self.build()
        self.write("config", self.cfg)
        self.dec.write_bytes(model("decode", cache_type=2048))
        with self.assertRaisesRegex(ValueError, "KV layouts"):
            self.build()
        self.dec.write_bytes(model("decode", context=128))
        with self.assertRaisesRegex(ValueError, "context"):
            self.build()
        self.dec.write_bytes(model("decode"))
        self.emb.write_bytes(bytes(112))
        with self.assertRaisesRegex(ValueError, "FP16"):
            self.build()
        self.assertFalse(self.out.exists())

    def test_missing_flash(self):
        self.pre.write_bytes(model("prefill", flash=None))
        self.dec.write_bytes(model("decode", flash=None))
        with self.assertRaisesRegex(ValueError, "attention"):
            self.build()
        self.assertFalse(self.build(flash_attention=False)["flash_attention"])

    def test_conflicting_tokens(self):
        self.write(
            "tokenizer_config", dict(added_tokens_decoder={"1": dict(content="other")})
        )
        with self.assertRaisesRegex(ValueError, "Conflicting token"):
            self.build()
        self.assertFalse(self.out.exists())

    def test_large_offsets(self):
        header = gg._header({}, {"first": 2**34 + 1, "second": 128})
        self.assertIn(struct.pack("<IQIQ", 1, 128, 24, 2**34 + 32), header)
