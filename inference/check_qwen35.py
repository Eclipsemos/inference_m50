"""Check M2 packaging and compare XH2 text generation to BF16 reference tokens."""

import argparse
import json
from pathlib import Path

from chat import Chat, encode_prompt
from engine import QwenEngine
from houmo_gguf import HoumoGGUF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    ref = args.reference or args.model.with_name("reference.json")
    cases = json.loads(ref.read_text(encoding="utf-8"))
    if not cases:
        parser.error("Empty reference")
    model = HoumoGGUF(args.model)
    chat = Chat(model)
    engine = None if args.inputs_only else QwenEngine(model, args.device)
    matches = 0
    for index, row in enumerate(cases, 1):
        ids = encode_prompt(chat.tokenizer, row["prompt"])
        if len(ids) != row["length"]:
            raise ValueError(f"Prompt length mismatch for case {index}")
        expected = row["tokens"].copy()
        if expected and expected[-1] in chat.stop_ids:
            expected.pop()
        if chat.tokenizer.decode(expected) != row["answer"]:
            raise ValueError(f"Reference decoding mismatch for case {index}")
        if engine is None:
            continue
        actual = list(engine.generate(ids, chat.stop_ids, limit=32, cache=False))
        matches += actual == expected
        print(index, len(ids), actual == expected, repr(chat.tokenizer.decode(actual)))
    if engine is None:
        print(
            f"Validated {len(cases)} prompts and reference decodings without XH2 execution"
        )
    else:
        print(f"XH2 matches excluding stop tokens: {matches}/{len(cases)}")
        if matches != len(cases):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
