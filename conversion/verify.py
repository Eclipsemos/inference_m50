"""Verify that the text GGUF contains the compiled graphs and source tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path

from houmo_gguf import HoumoGGUF


def verify(path, build, raw, context=262144):
    model = HoumoGGUF(path)
    expected = {
        "name": "qwen3.5-0.8b_decode",
        "context_length": context,
        "core_num": 2,
        "version": "v1.5.0",
    }
    for key, value in expected.items():
        if model.info.get(key) != value:
            raise ValueError(f"Expected {key}={value}, got {model.info.get(key)}")
    cfg = json.loads(model.read_text("config.json"))
    text = cfg["text_config"]
    shape = (text["vocab_size"], text["hidden_size"])
    if cfg["model_type"] != "qwen3_5" or model.embedding.shape != shape:
        raise ValueError(f"Expected Qwen3.5 embedding {shape}")
    files = {
        "prefill.hmm": build / "qwen3.5-0.8b_prefill.hmm",
        "decoder.hmm": build / "qwen3.5-0.8b_decode.hmm",
        "tokenizer.json": raw / "tokenizer.json",
        "config.json": raw / "config.json",
    }
    with path.open("rb") as packed:
        for name, source in files.items():
            offset, length = model.files[name]
            packed.seek(offset)
            digest = hashlib.sha256()
            if length != source.stat().st_size:
                raise ValueError(f"Length mismatch for {name}")
            with source.open("rb") as original:
                while length:
                    block = packed.read(min(4 << 20, length))
                    if not block or block != original.read(len(block)):
                        raise ValueError(f"Byte mismatch for {name}")
                    digest.update(block)
                    length -= len(block)
            print(digest.hexdigest(), name)
    print(json.dumps(model.info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--context", type=int, default=262144)
    args = parser.parse_args()
    verify(args.gguf, args.build, args.raw, args.context)
