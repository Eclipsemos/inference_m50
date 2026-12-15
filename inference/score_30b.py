#!/usr/bin/env python3
"""Board-side: one GGUF per process. Separate generation and forced scoring."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np


def forced(engine, ids, answer):
    x, _ = engine._prompt(ids, False, None)
    nll = 0.0
    hits = 0
    for i, t in enumerate(answer):
        if i:
            engine._run(engine.decode, [answer[i - 1]], len(ids) + i - 1)
            x = engine.decode.get_output("logits").numpy()[0]
        x = x.reshape(-1).astype("f8")
        if x.size != 151936 or not np.isfinite(x).all():
            raise ValueError("Invalid logits")
        hits += int(x.argmax() == t)
        x -= x.max()
        nll += math.log(np.exp(x).sum()) - float(x[t])
    return dict(nll=nll, hits=hits, count=len(answer))


def generate(engine, chat, ids, n):
    start = perf_counter()
    tokens = []
    for t in engine.generate(ids, chat.stop_ids, n, cache=False):
        if not tokens:
            first = perf_counter()
        tokens.append(t)
    end = perf_counter()
    return dict(
        output=len(tokens),
        total_ms=(end - start) * 1000,
        ttft_ms=(first - start) * 1000 if tokens else None,
        decode_tps=(len(tokens) - 1) / (end - first) if len(tokens) > 1 else None,
        answer=chat.tokenizer.decode(tokens),
    )


def main():
    from houmo_gguf import HoumoGGUF
    from engine import QwenEngine
    from chat import Chat

    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("cases", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("-n", type=int, default=64)
    a = p.parse_args()
    if a.rounds < 1 or a.n < 2:
        p.error("Invalid repetitions or length")
    model = HoumoGGUF(a.model)
    chat = Chat(model)
    if (
        model.info["core_num"] != 2
        or chat.context != 16384
        or model.embedding.shape != (151936, 2048)
    ):
        raise ValueError(model.info)
    cases = a.cases.read_bytes().replace(b"\r\n", b"\n")
    prepared = []
    for line in cases.splitlines():
        row = json.loads(line)
        ref = chat.tokenizer.encode(row["reference"], add_special_tokens=False).ids
        if not ref:
            raise ValueError("Empty reference")
        ids = chat.prepare(row["messages"], max(a.n, len(ref))).ids
        prepared.append((ids, ref))
    if not prepared:
        p.error("Expected at least one test case")
    engine = QwenEngine(model, a.device, mtp=False)
    if engine.block != 1 or engine.chunk != 256:
        raise ValueError("Unexpected graph")
    print(
        json.dumps(
            dict(
                model=model.path.name,
                cases_sha256=hashlib.sha256(cases).hexdigest(),
                case_count=len(prepared),
                rounds=a.rounds,
                limit=a.n,
                device=a.device,
            )
        ),
        flush=True,
    )
    generate(engine, chat, prepared[0][0], a.n)
    for i, (ids, ref) in enumerate(prepared):
        runs = [generate(engine, chat, ids, a.n) for _ in range(a.rounds)]
        quality = forced(engine, ids, ref)
        quality["ppl"] = math.exp(quality["nll"] / len(ref))
        rates = [r["decode_tps"] for r in runs]
        digest = hashlib.sha256(json.dumps([ids, ref]).encode()).hexdigest()
        print(
            json.dumps(
                dict(
                    case=i,
                    prompt=len(ids),
                    ids_sha256=digest,
                    quality=quality,
                    median_tps=median(rates) if None not in rates else None,
                    runs=runs,
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
