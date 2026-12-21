"""Check host prefix reuse against fresh M50 computation and CPU token IDs."""

from hashlib import sha256
import json
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from inference import xh2_runtime as rt
from .qwen35 import TextModel, load
from .qwen35_cache import PrefixCache
from .verify_fused import state_digests


def check(path, device, refs):
    model = TextModel(load(path), device, chunk_size=4)
    model.bind()
    cache = PrefixCache(model, 2)
    samples = []
    for path in refs:
        with np.load(path, allow_pickle=False) as f:
            samples.append((f["ids"].tolist(), f["generated"].tolist()))
    (a, target), (b, other) = samples
    seen = {}
    records = []
    for name, ids, expected, hit in [
        ("cold", a, target, 0),
        ("repeat", a, target, len(a) - 1),
        ("extend", a + target[:1], target[1:], len(a) - 1),
        ("unrelated", b, other, 0),
        ("evicted", a, target, 0),
    ]:
        start = perf_counter()
        used = cache.prepare(ids, len(expected))
        prefix_seconds = perf_counter() - start
        token = ids[-1]
        outputs, hashes = [], []
        for _ in expected:
            scores = model.forward(token)
            if not outputs:
                first = perf_counter() - start
            if not np.isfinite(scores).all():
                raise ValueError("Invalid scores")
            hashes.append(sha256(scores).hexdigest())
            token = int(scores.argmax())
            outputs.append(token)
        states = state_digests(model)
        if (
            used != hit
            or outputs != expected
            or model.position != len(ids) + len(expected) - 1
        ):
            raise ValueError(f"Prefix mismatch in {name}")
        if ids[: len(a)] == a:
            if not seen:
                seen = dict(scores=hashes, states=states)
            if seen["scores"][-len(hashes) :] != hashes or seen["states"] != states:
                raise ValueError(f"Restored computation changed in {name}")
        records.append(
            dict(
                name=name,
                prompt_tokens=len(ids),
                reused=used,
                generated=outputs,
                prefix_seconds=prefix_seconds,
                first_seconds=first,
                scores=hashes,
                states=states,
            )
        )
    return dict(
        device=device,
        cache_bytes=model.session.variants[0].plan["cache_bytes"],
        samples=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("refs", nargs=2, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    before = rt.free_bytes(args.device)
    row = check(args.model, args.device, args.refs)
    row.update(free_before=before, free_after=rt.free_bytes(args.device))
    if before != row["free_after"]:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
