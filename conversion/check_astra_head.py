"""Evaluate W4 and W8 output heads on identical 48-layer prompt states."""

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from astra_head import quantize4
from check_moe_logits import cosine, layer, plain
from check_moe_router import embeddings
from moe_full import Checkpoint, half


def check(path, ids):
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    ckpt = Checkpoint(path)
    x = embeddings(ckpt, ids)
    for i in range(48):
        x, _ = layer(ckpt, x, i, True)
    w = half(ckpt.read("model.norm.weight"))
    hidden = x * w / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6)
    head = half(ckpt.read("lm_head.weight"))
    parts = []
    for part in np.array_split(head, 64):
        q, s = quantize4(part, w)
        decoded = (q.astype(np.float32) * s).reshape(-1, len(part)).T
        weights = (part.astype(np.float32), plain(part, True), decoded)
        parts.append([hidden @ h.T for h in weights])
    ref, b1, v2 = (np.concatenate(p, axis=1) for p in zip(*parts))

    def measure(z):
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite logits")
        top = np.argsort(-z[-1])[:10].tolist()
        return dict(
            first=tok.decode(top[:1]),
            top=top,
            cosine_last=cosine(ref[-1], z[-1]),
            cosine_all=cosine(ref, z),
            top1_matched=int(sum(np.argmax(ref, axis=1) == np.argmax(z, axis=1))),
            top10_matched=sum(
                len(set(np.argsort(-a)[:10]) & set(np.argsort(-b)[:10]))
                for a, b in zip(ref, z)
            ),
        )

    return dict(ids=ids, reference=measure(ref), w8=measure(b1), head4=measure(v2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    baseline = Path(__file__).parent / "baselines/qwen30b-m35/b1.json"
    ids = json.loads(baseline.read_text(encoding="utf-8"))["template"]["ids"]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(check(args.source, ids), stream, indent=2, ensure_ascii=False)
