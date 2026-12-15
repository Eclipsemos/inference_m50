"""Export an isolated first Qwen3-MoE layer with a 1024-row test vocabulary."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .autoround import Checkpoint, DTYPES
else:
    from autoround import Checkpoint, DTYPES


VOCAB = 1024
PREFIX = "model.layers.0."
HEADS = {"model.embed_tokens.weight", "lm_head.weight"}


def positive_scale(codes, scales, bits):
    """Move the scale sign into signed SSFP codes, saturating positive overflow."""
    if bits not in (4, 8) or codes.dtype != np.int8:
        raise ValueError("Expected signed INT4 or INT8 codes")
    limit = 1 << (bits - 1)
    flipped = np.where(scales < 0, -codes.astype(np.int16), codes)
    return np.minimum(flipped, limit - 1).astype(np.int8), np.abs(scales)


def selection(ckpt):
    for name, (path, offset, size) in ckpt.locations.items():
        if name in HEADS:
            size = VOCAB * ckpt.shapes[name][1][1] * 2
        elif not name.startswith(PREFIX) and name != "model.norm.weight":
            continue
        yield name, path.stem, offset, size


def read_block(ckpt, directory):
    """Read contiguous HTTP ranges, including tensors crossing a slice boundary."""
    segments = {}
    for path in directory.glob("*.slice"):
        shard, offset, size, _ = path.name.rsplit(".", 3)
        if path.stat().st_size != int(size):
            raise ValueError(f"Wrong slice size for {path}")
        segments.setdefault(shard, []).append((int(offset), int(size), path))
    for pieces in segments.values():
        pieces.sort()
    data = {}
    for name, shard, start, nbytes in selection(ckpt):
        dtype, shape = ckpt.shapes[name]
        if name in HEADS:
            shape = [VOCAB, shape[1]]
        buf = bytearray()
        for offset, size, path in segments.get(shard, []):
            pos = start + len(buf)
            if offset <= pos < offset + size:
                with path.open("rb") as f:
                    f.seek(pos - offset)
                    buf.extend(f.read(nbytes - len(buf)))
            if len(buf) == nbytes:
                break
        if len(buf) != nbytes:
            raise ValueError(f"Missing bytes for {name}")
        data[name] = np.frombuffer(buf, dtype=DTYPES[dtype]).reshape(shape)
    return data


def build_model(directory, output):
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    ckpt = Checkpoint(directory, directory)
    data = read_block(ckpt, directory / "block0")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8-sig"))
    config.pop("quantization_config")
    config.update(
        num_hidden_layers=1,
        vocab_size=VOCAB,
        bos_token_id=1,
        eos_token_id=2,
        max_window_layers=1,
        pad_token_id=0,
    )
    cfg = Qwen3MoeConfig.from_dict(config)
    cfg._attn_implementation = "eager"
    # Non-persistent rotary buffers must be materialized for the SDK wrapper.
    from transformers.modeling_utils import no_init_weights

    with no_init_weights():
        model = Qwen3MoeForCausalLM(cfg)
    weights = {}
    codes = {}
    formats = Counter()
    for name, spec in ckpt.layers.items():
        if not name.startswith(PREFIX):
            continue
        packed = {k: data.pop(name + "." + k) for k in spec.layout()}
        q, w = spec.weights(packed)
        codes[name] = torch.from_numpy(q)
        weights[name + ".weight"] = torch.from_numpy(w)
        formats[f"W{spec.bits}G{spec.group}"] += 1
    for name, raw in data.items():
        if ckpt.shapes[name][0] != "BF16":
            raise ValueError(name)
        weights[name] = torch.from_numpy(raw).view(torch.bfloat16).half()
    model.load_state_dict(weights, strict=True, assign=True)
    for name, value in codes.items():
        model.get_submodule(name).register_buffer(
            "quant_weight", value, persistent=False
        )
    if len(codes) != 388 or cfg.num_experts != 128 or cfg.num_experts_per_tok != 8:
        raise ValueError("Expected all attention projections and 128 experts")
    print("Imported", formats, flush=True)
    model.eval()
    cfg.save_pretrained(output)
    return model, formats


def export(directory, output, router=None):
    import torch
    from xhquant.api import DeviceType, QuantScheme, xhquant_init
    from xh_model_zoo.xh_llm.models.qwen3moe import Qwen3MoeConvertConfig
    from xh_model_zoo.xh_llm.models.qwen3moe.qwen_moe_converter import (
        Qwen3MoeConverterXH2a,
    )

    xhquant_init(None, False)
    output.mkdir(parents=True)
    native, formats = build_model(directory, output)
    scheme = QuantScheme(target_device=DeviceType.XH2a, quant_type="w4a8h0_ssfp")
    if router:
        scheme.nodes[PREFIX + "mlp.gate"] = router
    if formats["W8G128"]:
        for kind in "qkvo":
            scheme.nodes[PREFIX + "self_attn." + kind + "_proj"] = "w8a8h0_ssfp"
    config = Qwen3MoeConvertConfig(
        batch_size=1,
        context_length=2048,
        input_sequence_length=256,
        quant_scheme=scheme,
        quant_weight=None,
        num_logits_to_keep=1,
    )

    class BlockConverter(Qwen3MoeConverterXH2a):
        def load_hf_model(self, hf_model_dir, **kwargs):
            self.hf_model_path = hf_model_dir
            return native

    with torch.no_grad():
        BlockConverter(config)._convert(str(output), str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--router", help="override the router's XH2 quantization scheme"
    )
    args = parser.parse_args()
    export(args.directory.resolve(), args.output.resolve(), args.router)
