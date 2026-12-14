"""Capture greedy BF16 answers with the same single-turn prompt as M1.5."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import Qwen3_5ForConditionalGeneration

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = args.root
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    root, dtype=torch.bfloat16, device_map={"": "cuda:0"}, local_files_only=True
).eval()
questions = [
    "中国的首都是哪里？请只回答城市名称。",
    "计算 17 + 25，只写结果。",
    "Translate 'good morning' into French.",
    "水的化学式是什么？",
    "我的代号是蓝鲸。"
    + "这是一段用来填充上下文的文字。" * 65
    + "我的代号是什么？只回答代号。",
]
results = []
with torch.inference_mode():
    for q in questions:
        ids = tok.encode(
            f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        ).ids
        t = torch.tensor([ids], device="cuda")
        out = model.generate(
            t,
            attention_mask=torch.ones_like(t),
            max_new_tokens=32,
            do_sample=False,
            temperature=None,
            top_k=None,
            top_p=None,
            pad_token_id=tok.token_to_id("<|endoftext|>"),
            eos_token_id=[
                tok.token_to_id("<|im_end|>"),
                tok.token_to_id("<|endoftext|>"),
            ],
        )[0, len(ids) :].tolist()
        results.append(
            {"prompt": q, "length": len(ids), "tokens": out, "answer": tok.decode(out)}
        )
        print(len(ids), repr(tok.decode(out)))
args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
