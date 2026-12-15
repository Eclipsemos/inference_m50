"""Paired TCIM decoding tests for the Intel Instruct adaptation on M50."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers.decoders import DecodeStream

from astra import Astra
from chat import Chat
from compare_30b import PROMPT
from houmo_gguf import HoumoGGUF
from retrieve_30b import cases


def measure(engine, chat, mode, ids, limit):
    engine.mode = mode
    tokens = []
    stream = DecodeStream(skip_special_tokens=True)
    start = perf_counter()
    for t in engine.generate(ids, chat.stop_ids, limit, cache=False):
        if not tokens:
            first = perf_counter()
        tokens.append(t)
        stream.step(chat.tokenizer, t)
    end = perf_counter()
    if len(tokens) < 2 or engine.stats.cached:
        raise ValueError("Insufficient output or a cache hit")
    return tokens, dict(
        mode=mode,
        n=len(ids),
        out=len(tokens),
        ttft_ms=1000 * (first - start),
        total_ms=1000 * (end - start),
        tps=(len(tokens) - 1) / (end - first),
        sha256=hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model = HoumoGGUF(args.model)
    chat = Chat(model)
    ids = chat.prepare([dict(role="user", content=PROMPT)], 256).ids
    engine = Astra(model, args.device)
    if len(ids) != 29 or not engine.supported:
        raise ValueError("Expected the 29-token workload and the 16K b1 graph")
    modes = ["stock", "fast"]
    if callable(getattr(engine.decode, "sync", None)):
        modes.append("overlap")
    reference = None
    with args.output.open("x", encoding="utf-8") as log:
        for i in range(7):
            offset = i % len(modes)
            order = modes[offset:] + modes[:offset]
            if i and i % 2 == 0:
                order.reverse()
            for mode in order:
                tokens, row = measure(engine, chat, mode, ids, 256)
                if reference is None:
                    reference = tokens
                row.update(round=i, match=tokens == reference)
                print(json.dumps(row), file=log, flush=True)
                if len(tokens) != 256 or not row["match"]:
                    raise ValueError(row)
        for n, answer, prompt in cases():
            if answer != "785143":
                continue
            ids = chat.prepare([dict(role="user", content=prompt)], 32).ids
            if n != len(ids):
                raise ValueError("Unexpected token count")
            for mode in modes:
                tokens, row = measure(engine, chat, mode, ids, 32)
                if mode == "stock":
                    reference = tokens
                row.update(
                    answer=chat.tokenizer.decode(tokens), match=tokens == reference
                )
                print(json.dumps(row), file=log, flush=True)
                if not row["match"] or row["answer"] != answer:
                    raise ValueError(row)


if __name__ == "__main__":
    main()
