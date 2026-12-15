"""Check M2 packaging and compare XH2 text generation to BF16 reference tokens."""

import argparse
import json
import time
from pathlib import Path

from chat import Chat, encode_prompt
from engine import QwenEngine
from houmo_gguf import HoumoGGUF


def check_retrieval(engine, chat):
    """Keep the same 32K retrieval task across builds with different limits."""
    rows = [
        f"观测记录{i:04d}：天气晴朗，风力二级，仪器运转正常。\n" for i in range(1817)
    ]
    rows.insert(len(rows) // 2, "特别通知：本次科考任务的代号是蓝鲸。\n")
    prompt = "".join(rows) + "本次科考任务的代号是什么？只回答代号。"
    ids = encode_prompt(chat.tokenizer, prompt)
    if len(ids) != 32742:
        raise ValueError(f"Unexpected retrieval prompt length {len(ids)}")
    start = time.monotonic()
    output = list(engine.generate(ids, chat.stop_ids, 16, cache=False))
    elapsed = time.monotonic() - start
    answer = chat.tokenizer.decode(output)
    passed = answer.strip() == "蓝鲸"
    print(f"Retrieval: {len(ids)} input in {elapsed:.2f}s, {passed=}, {answer!r}")
    return passed


def check_boundary(engine, tokenizer):
    """Exercise the last prefill chunk and decoding up to the engine limit."""
    limit = 8
    prompt_length = engine.context - limit
    pattern = tokenizer.encode("One two three four. ", add_special_tokens=False).ids
    ids = (pattern * (prompt_length // len(pattern) + 1))[:prompt_length]
    # Ignore stop tokens in this synthetic length test.
    start = time.monotonic()
    tokens = list(engine.generate(ids, set(), limit, cache=False))
    if len(tokens) != limit:
        raise ValueError("Context boundary generation stopped early")
    elapsed = time.monotonic() - start
    print(f"Boundary: {len(ids)} input + {len(tokens)} output in {elapsed:.2f}s")
    try:
        next(engine.generate(ids, set(), limit + 1, cache=False))
    except ValueError as exc:
        if (
            f"Invalid input or generation length for context {engine.context}"
            not in str(exc)
        ):
            raise
    else:
        raise ValueError("Excess generation length accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true")
    mode.add_argument(
        "--boundary", action="store_true", help="also fill the entire context on XH2"
    )
    parser.add_argument(
        "--retrieval", action="store_true", help="also check 32K midpoint retrieval"
    )
    args = parser.parse_args()
    if args.retrieval and args.inputs_only:
        parser.error("--retrieval requires XH2 execution")
    ref = args.reference or args.model.with_name("reference.json")
    cases = json.loads(ref.read_text(encoding="utf-8"))
    if not cases:
        parser.error("Empty reference")
    model = HoumoGGUF(args.model)
    chat = Chat(model)
    if args.retrieval and chat.context < 32768:
        parser.error("--retrieval requires a context of at least 32768 tokens")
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
        if args.boundary:
            check_boundary(engine, chat.tokenizer)
        retrieved = not args.retrieval or check_retrieval(engine, chat)
        if matches != len(cases) or not retrieved:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
