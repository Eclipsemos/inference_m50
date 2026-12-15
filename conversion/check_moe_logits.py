"""Measure weight conversion alone with FP32 activations on one full prompt."""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from moe_full import Checkpoint, half, quantize8
from check_moe_router import attention, embeddings


def weights(source, name, adapted):
    spec = source.layers[name]
    codes, s = spec.unpack(source.packed(name))
    groups = codes.reshape(spec.outputs, -1, spec.group)
    if adapted:
        # Only the most-negative code with a negative scale overflows on negation.
        groups = np.where(
            (groups == -(1 << (spec.bits - 1))) & (s.T[:, :, None] < 0),
            groups + 1,
            groups,
        )
    return (groups.astype(np.float32) * s.T[:, :, None]).reshape(codes.shape)


def plain(weight, adapted):
    if not adapted:
        return weight.astype(np.float32)
    q, s = quantize8(weight)
    return (q.astype(np.float32) * s).reshape(-1, len(weight)).T


def layer(source, x, index, adapted):
    def linear(name):
        return weights(source, name, adapted)

    residual, h = attention(source, x, index, linear)
    pre = f"model.layers.{index}.mlp."
    gate = plain(half(source.read(pre + "gate.weight")), adapted)
    scores = h @ gate.T
    experts = np.argsort(-scores, axis=1, kind="stable")[:, :8]
    scores = np.take_along_axis(scores, experts, axis=1)
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    y = np.zeros_like(h)
    for e in np.unique(experts):
        row, col = np.nonzero(experts == e)
        k = pre + f"experts.{e}."
        g = h[row] @ linear(k + "gate_proj").T
        up = h[row] @ linear(k + "up_proj").T
        act = (g / (1 + np.exp(np.clip(-g, -80, 80)))) * up
        y[row] += (act @ linear(k + "down_proj").T) * p[row, col, None]
    result = residual + y
    if not np.isfinite(result).all():
        raise ValueError(index)
    return result, experts


def cosine(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def check(path, out, prompt):
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    ids = tok.encode(
        "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
    ).ids
    ckpt = Checkpoint(path)
    a = b = embeddings(ckpt, ids)
    result = dict(ids=ids, layers=[])
    for i in range(48):
        a, ea = layer(ckpt, a, i, False)
        b, eb = layer(ckpt, b, i, True)
        hits = (ea[:, :, None] == eb[:, None, :]).any(axis=-1).sum()
        row = dict(layer=i, cosine=cosine(a, b), matched=int(hits), total=int(ea.size))
        print(row, flush=True)
        result["layers"].append(row)
    w = half(ckpt.read("model.norm.weight"))
    head = half(ckpt.read("lm_head.weight"))

    def logits(x, adapted):
        h = x[-1] * w / np.sqrt(np.mean(x[-1] ** 2) + 1e-6)
        return np.concatenate(
            [plain(chunk, adapted) @ h for chunk in np.array_split(head, 32)]
        )

    ref, est = logits(a, False), logits(b, True)
    for name, v in [("reference", ref), ("adapted", est)]:
        top = np.argsort(-v)[:10].tolist()
        result[name] = dict(top=top, first=tok.decode(top[:1]), scores=v[top].tolist())
    result["cosine"] = cosine(ref, est)
    print(result["cosine"], result["reference"], result["adapted"], flush=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--prompt",
        default="请用中文分点介绍卫星通信的基本原理、典型应用和主要限制，约五百字。",
    )
    args = parser.parse_args()
    check(args.source, args.output, args.prompt)
