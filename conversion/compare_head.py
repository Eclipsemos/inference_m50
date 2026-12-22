"""Compare two vocabulary heads on fixed histories and alternating greedy requests."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from inference import xh2_runtime as rt

from .qwen35 import TextModel, parallel_attention, load
from .compare_m50 import PROMPTS
from .verify_greedy import sample

CASES = (
    "Write a Python function that returns",
    "请用一句话解释光合作用的过程。",
    "La capitale du Japon est",
    "東京都で人気のある観光地は",
    "한국의 수도는",
    "Решите уравнение 2x + 4 = 10.",
    "Mañana vamos a visitar",
    "ما هي عاصمة مصر؟",
)


def check(models, ids, n, *, head_only=True):
    for m in models:
        m.reset()
        m.prefill(ids[:-1])
    token = ids[-1]
    results = []
    for _ in range(n):
        a, b = (m.forward(token) for m in models)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("Invalid logits")
        if head_only:
            for region in (slice(0, 131072), slice(245760, None)):
                np.testing.assert_array_equal(
                    a[region].view("u4"), b[region].view("u4")
                )
        token = int(a.argmax())
        results.append(
            dict(
                original=token,
                scheduled=int(b.argmax()),
                rmse=float(np.sqrt(np.mean((a - b) ** 2))),
                peak=float(abs(a - b).max()),
            )
        )
    return dict(ids=ids, results=results)


def run(paths, tokenizer, device, *, split_rms=False):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    models = []
    specs = []
    if split_rms and paths[0].resolve() != paths[1].resolve():
        raise ValueError("Use the same package twice to compare RMSNorm")
    for path in paths:
        split = split_rms and bool(models)
        free = rt.free_bytes(device)
        m = TextModel(
            parallel_attention(load(path)),
            device,
            chunk_size=4,
            linked=True,
            history=True,
            split_rms=split,
        )
        m.bind()
        m.bind_greedy()
        models.append(m)
        specs.append(
            dict(
                name=path.name,
                split_rms=split,
                bytes=path.stat().st_size,
                resident=free - rt.free_bytes(device),
                steps=len(m.session.variants[0].steps),
            )
        )
        sample(m, PROMPTS[0], 2, True)
    pairs = []
    n = 8
    for r in range(3):
        for j, ids in enumerate(PROMPTS):
            first = (r + j) % 2
            values = [None, None]
            for i in (first, 1 - first):
                values[i] = sample(models[i], ids, n, True)
            if (
                not split_rms
                and values[0]["tokens"] == values[1]["tokens"]
                and values[0]["state"] != values[1]["state"]
            ):
                raise ValueError("State changed on an identical history")
            pairs.append(dict(first=first, original=values[0], scheduled=values[1]))
    cases = [
        check(models, tok.encode(t).ids, 4, head_only=not split_rms) for t in CASES
    ]
    return dict(device=device, n=n, specs=specs, pairs=pairs, cases=cases)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs=2)
    p.add_argument("tokenizer", type=Path)
    p.add_argument(
        "--split-rms",
        action="store_true",
        help="Compare the same package with and without striped RMSNorm",
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    a = p.parse_args()
    before = rt.free_bytes(a.device)
    row = run(a.paths, a.tokenizer, a.device, split_rms=a.split_rms)
    after = rt.free_bytes(a.device)
    if after != before:
        raise ValueError("Device memory changed")
    with a.o.open("x") as f:
        print(json.dumps(dict(row, free_before=before, free_after=after)), file=f)
