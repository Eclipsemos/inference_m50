"""Compare expert routing on the same hidden states before and after W8 rounding."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .moe_full import Checkpoint, half, quantize8
else:
    from moe_full import Checkpoint, half, quantize8


def routing(raw, encoded, hidden):
    a = hidden.astype(np.float32) @ raw.astype(np.float32).T
    b = hidden.astype(np.float32) @ encoded.astype(np.float32).T
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite gate logits")

    def experts(logits):
        return np.argsort(-logits, axis=1, kind="stable")[:, :8]

    ref, alt = experts(a), experts(b)
    hits = (ref[:, :, None] == alt[:, None, :]).any(axis=-1).sum(axis=1)
    return dict(
        tokens=len(a),
        top1=int(np.count_nonzero(ref[:, 0] == alt[:, 0])),
        exact_set=int(np.count_nonzero(hits == 8)),
        matched_experts=int(hits.sum()),
        relative_l2=float(np.linalg.norm(b - a) / np.linalg.norm(a)),
    )


def load_gate(path, layer):
    import onnx

    model = onnx.load(path, load_external_data=False)
    prefix = f"model.layers.{layer}.mlp.gate."
    gate = next(
        n
        for n in model.graph.node
        if n.op_type == "Linear" and n.input[1] == prefix + "qweight"
    )
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in gate.attribute}
    if attrs["mode"] != b"ssfp" or attrs["hmfp_weight_hidden_bit"] != 0:
        raise ValueError("Expected SSFP")
    params = {
        v.name: onnx.numpy_helper.to_array(v, base_dir=str(path.parent))
        for v in model.graph.initializer
        if v.name.startswith(prefix)
    }
    w = params[prefix + "qweight"].astype(np.float32) * params[prefix + "scale_or_exp"]
    return attrs["hmfp_weight_man_bit"], w.reshape(-1, 128).T


def compare(raw, hidden, graphs, layer):
    rows = []
    for path in graphs:
        bits, gate = load_gate(path, layer)
        rows.append(dict(graph=str(path), bits=bits, **routing(raw, gate, hidden)))
    return rows


def embeddings(source, ids):
    p, offset, _ = source.locations["model.embed_tokens.weight"]
    embed = np.memmap(p, dtype="<u2", mode="r", offset=offset, shape=(151936, 2048))
    return half(embed[ids]).astype(np.float32)


def attention(source, x, index, linear):
    """Residual + post-attention RMSNorm for a single unpadded sequence."""
    pre = f"model.layers.{index}."
    attn = pre + "self_attn."

    def rms(x, name):
        w = half(source.read(pre + name + ".weight"))
        return x * w / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)

    def weight(kind):
        name = attn + kind + "_proj"
        return linear(name)

    def rotary(x):
        angles = np.arange(x.shape[1], dtype=np.float32)[:, None] * np.power(
            1e7, -np.arange(64, dtype=np.float32) / 64
        )
        c, s = np.cos(angles), np.sin(angles)
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate((a * c - b * s, b * c + a * s), axis=-1)

    y = rms(x, "input_layernorm")
    q, k, v = [
        (y @ weight(kind).T).reshape(len(x), -1, 128).transpose(1, 0, 2)
        for kind in "qkv"
    ]
    q = rotary(rms(q, "self_attn.q_norm"))
    k = rotary(rms(k, "self_attn.k_norm"))
    scores = q @ k.repeat(8, axis=0).transpose(0, 2, 1) / np.sqrt(np.float32(128))
    rows, cols = np.triu_indices(len(x), 1)
    scores[:, rows, cols] = -np.inf
    a = np.exp(scores - scores.max(axis=-1, keepdims=True))
    context = (a / a.sum(axis=-1, keepdims=True)) @ v.repeat(8, axis=0)
    z = context.transpose(1, 0, 2).reshape(len(x), -1) @ weight("o").T
    return x + z, rms(x + z, "post_attention_layernorm")


def hidden_states(source, ids):
    def linear(name):
        return source.layers[name].weights(source.packed(name))[1].astype(np.float32)

    return attention(source, embeddings(source, ids), 0, linear)[1]


def check(directory, graphs):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    source = Checkpoint(directory)
    prompts = [
        "请用中文分点介绍卫星通信的基本原理、典型应用和主要限制，约五百字。",
        "What is the capital of France? Reply with the city only.",
        "写一个 Python 函数，返回斐波那契数列前 n 项。",
        "计算 (123 + 45) × 6 并说明步骤。",
    ]
    ids = [
        tokenizer.encode(
            "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        ).ids
        for p in prompts
    ]
    hidden = np.concatenate([hidden_states(source, row) for row in ids])
    raw = half(source.read("model.layers.0.mlp.gate.weight"))
    q, s = quantize8(raw)
    w8 = (q.astype(np.float32) * s).reshape(-1, 128).T
    return dict(
        lengths=list(map(len, ids)),
        w8=routing(raw, w8, hidden),
        graphs=compare(raw, hidden, graphs, 0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("graphs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(check(args.source, args.graphs), indent=2))
