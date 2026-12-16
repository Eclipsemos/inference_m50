"""Stream Intel Instruct weights into a repeated Qwen3-MoE XH2 graph."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

if __package__:
    from .astra_head import quantize4
    from .autoround import Checkpoint
    from .moe_block import PREFIX, positive_scale
else:
    from astra_head import quantize4
    from autoround import Checkpoint
    from moe_block import PREFIX, positive_scale

REV = "4db21fb419f121a1fb71dcae047de1c56bad3ad1"
REPO = "Intel/Qwen3-30B-A3B-Instruct-2507-int4-mixed-AutoRound"


def verify_source(directory):
    meta = json.loads((directory / "metadata.json").read_text())
    if meta["sha"] != REV or meta["id"] != REPO:
        raise ValueError("Expected the pinned Intel Instruct snapshot")
    seen = set()
    for item in meta["siblings"]:
        name = item["rfilename"]
        if name.startswith(".") or name.endswith(".md"):
            continue
        if Path(name).name != name or name in seen:
            raise ValueError(name)
        seen.add(name)
        path = directory / name
        if path.stat().st_size != item["size"]:
            raise ValueError(name)
        if "lfs" in item:
            digest = hashlib.sha256()
            expected = item["lfs"]["sha256"]
        else:
            digest = hashlib.sha1(f"blob {item['size']}\0".encode())
            expected = item["blobId"]
        with path.open("rb") as f:
            while data := f.read(8 << 20):
                digest.update(data)
        if digest.hexdigest() != expected:
            raise ValueError(f"Hash mismatch for {name}")
        print("Verified", name, flush=True)
    source = Checkpoint(directory)
    if len(source.layers) != 48 * 388 or not set(source.shards).issubset(seen):
        raise ValueError("Incomplete checkpoint")
    return source


def half(raw):
    """BF16 storage to FP16 without requiring a CUDA allocation."""
    return (raw.astype("<u4") << 16).view("<f4").astype("<f2")


def quantize8(weight):
    """Symmetric W8 groups of 64 input channels for the router and vocabulary."""
    w = weight.T.reshape(-1, 64, weight.shape[0]).astype(np.float32)
    scales = np.maximum(np.max(np.abs(w), axis=1, keepdims=True) / 127, 2**-24).astype(
        "<f2"
    )
    if not np.isfinite(scales).all():
        raise ValueError("Non-finite scales")
    return np.clip(np.rint(w / scales), -127, 127).astype(np.int8), scales


def projection(source, key, stats):
    spec = source.layers[key]
    attn = ".self_attn." in key
    if (spec.bits, spec.group) != ((8, 128) if attn else (4, 64)):
        raise ValueError(key)
    q, s = spec.unpack(source.packed(key))
    codes = q.T.reshape(-1, 64, spec.outputs)
    scales = s.repeat(spec.group // 64, axis=0)[:, None, :]
    target, scale = positive_scale(codes, scales, spec.bits)
    stats.update(
        projections=1,
        weights=q.size,
        clipped=int(
            np.count_nonzero((scales < 0) & (codes == -(1 << (spec.bits - 1))))
        ),
    )
    return target, scale


def layer_arrays(source, index, stats, quantizer=None):
    def convert(key):
        if quantizer is not None:
            return quantizer(key, stats)
        if key.endswith(".mlp.gate"):
            return quantize8(half(source.read(key + ".weight")))
        return projection(source, key, stats)

    pre = f"model.layers.{index}."
    for norm in (
        "input_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "post_attention_layernorm",
    ):
        yield pre + norm + ".norm.get_weight", half(source.read(pre + norm + ".weight"))
    for kind in "qkvo":
        key = pre + "self_attn." + kind + "_proj"
        q, s = convert(key)
        yield key + ".qweight", q
        yield key + ".scale_or_exp", s
    key = pre + "mlp.gate"
    q, s = convert(key)
    yield key + ".qweight", q
    yield key + ".scale_or_exp", s
    for kind in ("up", "gate", "down"):
        for e in range(128):
            key = pre + f"mlp.experts.{e}.{kind}_proj"
            q, s = convert(key)
            if e == 0:
                codes = np.empty((128, *q.shape), np.int8)
                scales = np.empty((128, *s.shape), np.float16)
            codes[e] = q
            scales[e] = s
        base = pre + f"mlp.moeblock.expert_{kind}_proj"
        yield base + "_qweight", codes
        yield base + "_scale_or_exp", scales
        del codes, scales


def name_at(name, i):
    return name.replace(PREFIX, f"model.layers.{i}.").replace(
        "model_layers_0_", f"model_layers_{i}_"
    )


def expand(model, layers, vocab, head_bits=8):
    """Repeat only the residual block. Keep rotary inputs and final head shared."""
    import onnx

    if not 1 <= layers <= 48:
        raise ValueError(layers)
    g = model.graph
    nodes = list(g.node)
    start = next(i for i, n in enumerate(nodes) if n.op_type == "RMSNorm")
    stop = next(i for i, n in enumerate(nodes) if n.op_type == "MoeBlock") + 2
    block = nodes[start:stop]
    if (
        block[0].input[0] != "input_1"
        or block[-1].op_type != "Add"
        or len(g.input) != 5
    ):
        raise ValueError("Unexpected SDK graph boundaries")
    outputs = {v for n in block for v in n.output}
    last = block[-1].output[0]
    info = {v.name: v for v in g.value_info}
    original_inputs = list(g.input)
    del g.input[3:]
    for cache in original_inputs[3:]:
        for i in range(layers):
            value = deepcopy(cache)
            value.name = name_at(value.name, i)
            g.input.append(value)
    del g.node[:]
    g.node.extend(nodes[:start])
    del g.value_info[:]
    for key, v in info.items():
        if key in outputs or key.startswith(PREFIX):
            continue
        value = deepcopy(v)
        if key.startswith("lm_head."):
            value.type.tensor_type.shape.dim[-1].dim_value = vocab
            if key.endswith(".scale_or_exp"):
                value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
        g.value_info.append(value)
    for i in range(layers):

        def remap(key):
            if key == "input_1" and i:
                return f"l{i - 1}_" + last
            if key in outputs:
                return f"l{i}_" + key
            return name_at(key, i)

        for old in block:
            n = deepcopy(old)
            n.name = f"layer{i}_" + old.name
            n.input[:] = [remap(v) for v in n.input]
            n.output[:] = [remap(v) for v in n.output]
            if old.op_type == "Linear" and ".mlp.gate." in old.input[1]:
                for a in n.attribute:
                    if a.name == "hmfp_weight_man_bit":
                        a.i = 8
            g.node.append(n)
        for key, v in info.items():
            if key in outputs or key.startswith(PREFIX):
                value = deepcopy(v)
                value.name = remap(key)
                g.value_info.append(value)
    for old in nodes[stop:]:
        n = deepcopy(old)
        n.input[:] = [f"l{layers - 1}_" + last if v == last else v for v in n.input]
        if n.op_type == "Linear" and n.input[1] == "lm_head.qweight":
            for a in n.attribute:
                if a.name == "hmfp_weight_man_bit":
                    a.i = head_bits
                if a.name == "out_features":
                    a.i = vocab
                if a.name == "mode":
                    a.s = b"ssfp"
                if a.name == "hmfp_weight_hidden_bit":
                    a.i = 0
        g.node.append(n)
    g.output[0].type.tensor_type.shape.dim[-1].dim_value = vocab
    # A single-block debug record from the exporter cannot describe the expanded model.
    props = {p.key: p.value for p in model.metadata_props if p.key != "graph_meta"}
    onnx.helper.set_model_props(model, props)


def write_tensor(f, name, array):
    import onnx

    a = np.ascontiguousarray(array)
    f.write(b"\0" * (-f.tell() % 64))
    t = onnx.TensorProto()
    t.name = name
    t.data_type = onnx.helper.np_dtype_to_tensor_dtype(a.dtype)
    t.dims.extend(array.shape)
    t.data_location = onnx.TensorProto.EXTERNAL
    for k, v in dict(location="weights.data", offset=f.tell(), length=a.nbytes).items():
        entry = t.external_data.add()
        entry.key = k
        entry.value = str(v)
    f.write(memoryview(a).cast("B"))
    return t


def set_weights(model, layers, template, tensors):
    import onnx

    g = model.graph
    init = list(g.initializer)
    del g.initializer[:]
    consumed = set()
    for param in init:
        for i in range(layers if param.name.startswith(PREFIX) else 1):
            name = name_at(param.name, i)
            if name in tensors:
                target = tensors[name]
                if not name.startswith("lm_head.") and (
                    target.dims != param.dims or target.data_type != param.data_type
                ):
                    raise ValueError(name)
                consumed.add(name)
            else:
                if param.name.startswith(PREFIX) and not any(
                    k in name for k in ("act_lut_", ".scalar")
                ):
                    raise ValueError(f"Missing weight {name}")
                target = deepcopy(param)
                target.name = name
                if onnx.external_data_helper.uses_external_data(target):
                    onnx.external_data_helper.load_external_data_for_tensor(
                        target, str(template.parent)
                    )
                    target.data_location = onnx.TensorProto.DEFAULT
                    del target.external_data[:]
            g.initializer.append(target)
    if consumed != set(tensors):
        raise ValueError("Unmapped weight")
    defined = {a.name for a in g.input} | {a.name for a in g.initializer}
    for n in g.node:
        if any(key and key not in defined for key in n.input) or any(
            k in defined for k in n.output
        ):
            raise ValueError(n.name)
        defined.update(n.output)
    if g.output[0].name not in defined:
        raise ValueError("No output")


def save_embedding(source, output, vocab=151936):
    import torch

    embedding = half(source.read("model.embed_tokens.weight")[:vocab])
    torch.save({"weight": torch.from_numpy(embedding)}, output / "token_embedding.pt")


def export(
    source,
    template,
    output,
    layers=48,
    vocab=151936,
    defer_embedding=False,
    head_bits=8,
    quantizer=None,
):
    import onnx

    if head_bits not in (4, 8):
        raise ValueError("Expected W4 or W8 output head")
    output.mkdir(parents=True)
    original = json.loads((source.directory / "config.json").read_text())
    config = dict(original)
    if quantizer is None:
        del config["quantization_config"]
    elif "quantization_config" in config or source.layers:
        raise ValueError("Independent conversion requires BF16 weights")
    config.update(num_hidden_layers=layers, max_window_layers=layers, vocab_size=vocab)
    hf = output / "hf_config"
    hf.mkdir()
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "generation_config.json",
        "chat_template.jinja",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
    ):
        if vocab == 151936 and (
            quantizer is None or (source.directory / name).is_file()
        ):
            shutil.copyfile(source.directory / name, hf / name)
    for directory in (hf, output):
        (directory / "config.json").write_text(json.dumps(config, indent=2))
    if not defer_embedding:
        save_embedding(source, output, vocab)
    meta = json.loads((template / "meta.json").read_text())
    meta.update(hf_model_path=str(hf.resolve()), model_name=output.name)
    meta["kv_cache"]["num_decoder_layers"] = layers
    nodes = {"lm_head": f"w{head_bits}a8h0_ssfp"}
    stats = []
    weightpath = output / "weights.data"
    with weightpath.open("xb") as f:
        tensors = {}
        for i in range(layers):
            counts = Counter()
            for name, array in layer_arrays(source, i, counts, quantizer):
                tensors[name] = write_tensor(f, name, array)
            if counts["projections"] != 388 or counts["weights"] != 622854144:
                raise ValueError(i)
            stats.append(counts)
            print(i, counts, flush=True)
            for key in ["mlp.gate"] + ["self_attn." + c + "_proj" for c in "qkvo"]:
                nodes[f"model.layers.{i}." + key] = "w8a8h0_ssfp"
        key = "model.norm.norm.get_weight"
        tensors[key] = write_tensor(f, key, half(source.read("model.norm.weight")))
        if quantizer is not None:
            q, s = quantizer("lm_head", Counter())
        else:
            head = half(source.read("lm_head.weight")[:vocab])
            if head_bits == 4:
                q, s = quantize4(head, half(source.read("model.norm.weight")))
            else:
                q, s = quantize8(head)
            del head
        for name, array in (("lm_head.qweight", q), ("lm_head.scale_or_exp", s)):
            tensors[name] = write_tensor(f, name, array)
    del q, s, array
    meta["quant_scheme"]["nodes"] = nodes
    for phase in ("decode", "prefill"):
        path = template / meta[phase + "_onnx"]
        model = onnx.load(path, load_external_data=False)
        expand(model, layers, vocab, head_bits)
        set_weights(model, layers, path, tensors)
        dest = output / "hmonnx" / phase / (phase + ".onnx")
        dest.parent.mkdir(parents=True)
        os.link(weightpath, dest.parent / "weights.data")
        dest.write_bytes(model.SerializeToString())
        meta[phase + "_onnx"] = str(dest.relative_to(output))
        print(phase, len(model.graph.node), len(model.graph.input), flush=True)
        del model
    (output / "audit.json").write_text(
        json.dumps(
            dict(
                revision=REV if quantizer is None else quantizer.revision,
                layers=stats,
                head_bits=head_bits,
            ),
            indent=2,
        )
    )
    (output / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, default=48, choices=range(1, 49))
    parser.add_argument("--head-bits", type=int, default=8, choices=(4, 8))
    args = parser.parse_args()
    export(
        verify_source(args.source),
        args.template,
        args.output,
        args.layers,
        head_bits=args.head_bits,
    )
