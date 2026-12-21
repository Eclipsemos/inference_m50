"""Exercise two independent resident workers through one local HTTP endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
from threading import Barrier
from time import perf_counter

from inference import xh2_runtime as rt
from .verify_service import completion, request, temporary


def pair(executor, base, chat):
    ready = Barrier(2, timeout=5)

    def invoke():
        ready.wait()
        return completion(base, chat)

    jobs = [executor.submit(invoke) for _ in range(2)]
    responses = sorted((f.result() for f in jobs), key=lambda s: s["device"])
    if [s["device"] for s in responses] != [0, 1]:
        raise ValueError("Expected both workers")
    return responses


def check(model, tokenizer, rounds):
    if type(rounds) is not int or rounds < 2:
        raise ValueError("Expected at least two rounds")
    before = [rt.free_bytes(d) for d in range(2)]
    with temporary(model, tokenizer, [0, 1]) as base, ThreadPoolExecutor(2) as executor:
        resident = [rt.free_bytes(d) for d in range(2)]
        samples = []
        start = perf_counter()
        for j in range(rounds):
            for chat in [False, True]:
                begin = perf_counter()
                responses = pair(executor, base, chat)
                elapsed = perf_counter() - begin
                expected = (21 if chat else 4) if j else 0
                if any(s["cached_tokens"] != expected for s in responses):
                    raise ValueError("Incorrect per-device cache")
                samples.append(dict(seconds=elapsed, responses=responses))
                print(j, chat, elapsed, flush=True)
            if request(base, "/health")["devices"] != [0, 1]:
                raise ValueError("Worker retired")
        seconds = perf_counter() - start
    gc.collect()
    after = [rt.free_bytes(d) for d in range(2)]
    if before != after:
        raise ValueError("Device memory changed")
    return dict(
        free_before=before,
        free_loaded=resident,
        free_after=after,
        seconds=seconds,
        rounds=rounds,
        samples=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    row = check(args.model, args.tokenizer, args.rounds)
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
