"""Audit Qwen3-30B-A3B safetensors and unpack symmetric AutoRound GPTQ layers."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


DTYPES = {"I32": "<i4", "F16": "<f2", "BF16": "<u2"}


@dataclass(frozen=True)
class Linear:
    inputs: int
    outputs: int
    bits: int
    group: int

    def layout(self):
        if self.bits not in (4, 8) or self.group not in (64, 128):
            raise ValueError(f"Unsupported quantization {self}")
        pack = 32 // self.bits
        if self.inputs % self.group or self.outputs % pack:
            raise ValueError(f"Unaligned linear {self}")
        groups = self.inputs // self.group
        return {
            "qweight": ("I32", [self.inputs // pack, self.outputs]),
            "qzeros": ("I32", [groups, self.outputs // pack]),
            "scales": ("F16", [groups, self.outputs]),
        }

    def unpack(self, tensors):
        """Return signed codes [out,in] and original signed scales [group,out]."""
        for key, (kind, shape) in self.layout().items():
            a = tensors[key]
            if a.dtype != np.dtype(DTYPES[kind]) or list(a.shape) != shape:
                raise ValueError(f"Unexpected {key} layout")
        scales = tensors["scales"]
        if not np.isfinite(scales).all():
            raise ValueError("Non-finite scales")
        shift = np.arange(0, 32, self.bits, dtype=np.uint32)
        mask = (1 << self.bits) - 1
        # AutoGPTQ v1 stores zero_point - 1, packed along output channels.
        zp = (tensors["qzeros"].view("<u4")[:, :, None] >> shift) & mask
        if not np.all(zp == (1 << (self.bits - 1)) - 1):
            raise ValueError("Expected symmetric AutoGPTQ v1 zero points")
        # qweight packs the input axis, low bits first. No g_idx/act-order.
        codes = (tensors["qweight"].view("<u4")[:, None, :] >> shift[:, None]) & mask
        signed = codes.reshape(self.inputs, self.outputs).astype(np.int16)
        signed -= 1 << (self.bits - 1)
        return signed.T.astype(np.int8, order="C"), scales

    def weights(self, tensors):
        """Match the SDK's general_qlinear_converter output layout."""
        codes, scales = self.unpack(tensors)
        grouped = codes.reshape(self.outputs, -1, self.group)
        weight = (grouped * scales.T[:, :, None]).reshape(codes.shape)
        if not np.isfinite(weight).all():
            raise ValueError("Dequantization overflow")
        return codes, np.ascontiguousarray(weight)


def expected(config):
    if config["model_type"] != "qwen3_moe" or config["tie_word_embeddings"]:
        raise ValueError("Expected untied Qwen3-MoE")
    q = config.get("quantization_config")
    if q is not None and (
        q.get("quant_method") != "auto-round"
        or q.get("packing_format") != "auto_round:auto_gptq"
        or q.get("data_type") != "int"
        or q.get("sym") is not True
        or q.get("desc_act", False)
    ):
        raise ValueError("Expected symmetric contiguous AutoRound AutoGPTQ")
    overrides = dict(q.get("extra_config", {})) if q else {}
    h, m = config["hidden_size"], config["moe_intermediate_size"]
    dim = config["head_dim"]
    heads, kv = config["num_attention_heads"] * dim, config["num_key_value_heads"] * dim
    shapes, layers = {}, {}

    def plain(key, *shape):
        if overrides.pop(key, {"bits": 16}) != {"bits": 16}:
            raise ValueError(f"Expected BF16 for {key}")
        shapes[key + ".weight"] = ("BF16", list(shape))

    def linear(key, inputs, outputs):
        if q is None:
            return plain(key, outputs, inputs)
        extra = overrides.pop(key, {})
        if set(extra) - {"bits", "group_size"}:
            raise ValueError(f"Unsupported override for {key}")
        spec = Linear(
            inputs,
            outputs,
            extra.get("bits", q["bits"]),
            extra.get("group_size", q["group_size"]),
        )
        layers[key] = spec
        for suffix, layout in spec.layout().items():
            shapes[key + "." + suffix] = layout

    for name in ("lm_head", "model.embed_tokens"):
        plain(name, config["vocab_size"], h)
    plain("model.norm", h)
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            plain(p + norm, h)
        plain(p + "mlp.gate", config["num_experts"], h)
        for norm in ("q_norm", "k_norm"):
            plain(p + "self_attn." + norm, dim)
        attn = p + "self_attn."
        # Some Intel configs include a fused alias alongside split Q/K/V.
        alias = overrides.pop(attn + "qkv_proj", None)
        if alias is not None and any(
            overrides.get(attn + k + "_proj") != alias for k in "qkv"
        ):
            raise ValueError("Inconsistent fused QKV override")
        for proj, width in (("q", heads), ("k", kv), ("v", kv)):
            linear(attn + proj + "_proj", h, width)
        linear(attn + "o_proj", heads, h)
        for j in range(config["num_experts"]):
            e = p + f"mlp.experts.{j}."
            linear(e + "gate_proj", h, m)
            linear(e + "up_proj", h, m)
            linear(e + "down_proj", m, h)
    if overrides:
        raise ValueError(f"Unknown override {next(iter(overrides))}")
    return shapes, layers


def read_header(path):
    with path.open("rb") as file:
        n = int.from_bytes(file.read(8), "little")
        if not 0 < n <= 100_000_000:
            raise ValueError("Unexpected safetensors header size")
        raw = file.read(n)
        if len(raw) != n:
            raise ValueError("Truncated header")
        header = json.loads(raw)
    header.pop("__metadata__", None)
    return n + 8, header


class Checkpoint:
    """Validate every shard header before reading any weight payload."""

    def __init__(self, directory, samples=None):
        self.directory = directory
        self.samples = samples
        config = json.loads((directory / "config.json").read_text(encoding="utf-8-sig"))
        index = json.loads(
            (directory / "model.safetensors.index.json").read_text(encoding="utf-8-sig")
        )
        self.shapes, self.layers = expected(config)
        mapping = index["weight_map"]
        if mapping.keys() != self.shapes.keys():
            raise ValueError("Unexpected index keys or missing tensors")
        self.locations = {}
        self.size = 0
        self.shards = sorted(set(mapping.values()))
        for shard in self.shards:
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError("Expected local safetensors file name")
            path = samples / (shard + ".header") if samples else directory / shard
            base, header = read_header(path)
            end = 0
            for key, item in sorted(header.items(), key=lambda x: x[1]["data_offsets"]):
                if mapping.get(key) != shard or key in self.locations:
                    raise ValueError(f"Unexpected shard for {key}")
                dtype, shape = self.shapes[key]
                size = math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize
                if (item["dtype"], item["shape"]) != (dtype, shape) or item[
                    "data_offsets"
                ] != [end, end + size]:
                    raise ValueError(f"Layout mismatch for {key}")
                self.locations[key] = (path, base + end, size)
                end += size
            if path.stat().st_size != base + (0 if samples else end):
                raise ValueError(f"Wrong length for {path.name}")
            self.size += end
        if (
            self.locations.keys() != mapping.keys()
            or self.size != index["metadata"]["total_size"]
        ):
            raise ValueError("Mismatched index and header totals")

    def read(self, key):
        path, offset, size = self.locations[key]
        if self.samples:
            path = self.samples / (key + ".bin")
            if path.stat().st_size != size:
                raise ValueError(f"Wrong sample size for {key}")
            offset = 0
        dtype, shape = self.shapes[key]
        with path.open("rb") as file:
            file.seek(offset)
            return np.fromfile(file, DTYPES[dtype], count=math.prod(shape)).reshape(
                shape
            )

    def packed(self, key):
        return {k: self.read(f"{key}.{k}") for k in self.layers[key].layout()}

    def torch_linear(self, key):
        """Construct one CPU layer with the SDK's weight and quant_weight fields."""
        import torch

        spec = self.layers[key]
        codes, weight = spec.weights(self.packed(key))
        layer = torch.nn.Linear(spec.inputs, spec.outputs, bias=False, device="meta")
        layer.weight = torch.nn.Parameter(torch.from_numpy(weight), requires_grad=False)
        layer.register_buffer("quant_weight", torch.from_numpy(codes))
        return layer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--samples", type=Path, help="Cached headers and tensor slices")
    parser.add_argument("--linear", action="append", default=[])
    args = parser.parse_args()
    ckpt = Checkpoint(args.directory, args.samples)
    counts = Counter(f"W{s.bits}G{s.group}" for s in ckpt.layers.values())
    report = dict(
        shards=len(ckpt.shards),
        tensors=len(ckpt.locations),
        payload_bytes=ckpt.size,
        quantized_linears=dict(counts),
        checked_payloads={},
    )
    for key in args.linear:
        spec = ckpt.layers[key]
        tensors = ckpt.packed(key)
        codes, weight = spec.weights(tensors)
        report["checked_payloads"][key] = dict(
            bits=spec.bits,
            group=spec.group,
            shape=list(weight.shape),
            negative_scales=int((tensors["scales"] < 0).sum()),
            signed_range=[int(codes.min()), int(codes.max())],
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
