"""Compare packed single-token inputs against individual uploads on the same GGUF."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from inference.engine import QwenEngine
from inference.houmo_gguf import HoumoGGUF
from inference.sampling import greedy
from inference import xh2_runtime as rt
from .compare_m50 import PROMPTS


def sample(engine, ids, n, packed):
    logits, _ = engine._prompt(ids, False, None)
    token = greedy(logits)
    tokens = []
    scores = sha256()
    elapsed = 0
    for pos in range(len(ids), len(ids) + n):
        start = perf_counter()
        if packed:
            logits = engine.decode_frame.step(token, pos)
        else:
            engine._run(engine.decode, [token], pos)
            logits = engine.decode.get_output("logits").numpy()[0]
        token = greedy(logits)
        elapsed += perf_counter() - start
        scores.update(logits.tobytes())
        tokens.append(token)
    return dict(tokens=tokens, seconds=elapsed, logits=scores.hexdigest())


def run(path, device, n):
    engine = QwenEngine(HoumoGGUF(path), device, mtp=False)
    if (
        engine.decode_frame is None
        or not 1 <= n <= engine.context - max(map(len, PROMPTS)) - 1
    ):
        raise ValueError("Expected a compatible text decoder and token count")
    for packed in (False, True):
        sample(engine, PROMPTS[0], 2, packed)
    pairs = []
    for r in range(3):
        for i, ids in enumerate(PROMPTS):
            first = (r + i) % 2
            values = [None, None]
            for k in (first, 1 - first):
                values[k] = sample(engine, ids, n, k)
            if any(values[0][key] != values[1][key] for key in ("tokens", "logits")):
                raise ValueError("Different logits with packed input")
            pairs.append(
                dict(first=first, ids=ids, original=values[0], packed=values[1])
            )
    return dict(
        device=device,
        model=path.name,
        n=n,
        pairs=pairs,
        upload_bytes=engine.decode_frame.host.nbytes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    row = run(args.model, args.device, args.tokens)
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(dict(row, free_before=before, free_after=after)), file=f)
