"""Compare decoder variants on fixed histories and alternating greedy requests."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from inference import xh2_runtime as rt

from .qwen35 import TextModel, parallel_attention, load
from .compare_m50 import PROMPTS
from .verify_greedy import sample
from .verify_qwen35 import compare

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


def check(models, ids, n, *, head_only=True, compact=False):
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
            regions = (
                (slice(0, 16384), slice(81920, None))
                if compact
                else (slice(0, 131072), slice(245760, None))
            )
            for region in regions:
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


def run(
    paths,
    tokenizer,
    device,
    *,
    split_rms=False,
    compact=False,
    batched_history=False,
    half_history=False,
    refs=(),
):
    from tokenizers import Tokenizer

    if half_history and batched_history:
        raise ValueError("Compare one history change at a time")
    batched_history = batched_history or half_history
    if batched_history and (
        compact or split_rms or not refs or paths[0].resolve() != paths[1].resolve()
    ):
        raise ValueError(
            "Batched history comparison requires the same package twice and CPU references"
        )
    if compact and (split_rms or not refs):
        raise ValueError("Compact comparison requires CPU references and fixed RMSNorm")
    tok = Tokenizer.from_file(str(tokenizer))
    models = []
    specs = []
    if split_rms and paths[0].resolve() != paths[1].resolve():
        raise ValueError("Use the same package twice to compare RMSNorm")
    for path in paths:
        split = compact or batched_history or (split_rms and bool(models))
        half = half_history and bool(models)
        batched = half_history or (batched_history and bool(models))
        free = rt.free_bytes(device)
        m = TextModel(
            parallel_attention(load(path)),
            device,
            chunk_size=4,
            linked=True,
            history=True,
            split_rms=split,
            te_controls=compact or batched_history,
            batched_history=batched,
            half_history=half,
            packed_norm=False,
            projected_conv=False,
            packed_gate=False,
            packed_mlp=False,
        )
        m.bind()
        m.bind_greedy()
        models.append(m)
        specs.append(
            dict(
                name=path.name,
                batched_history=batched,
                half_history=half,
                split_rms=split,
                bytes=path.stat().st_size,
                resident=free - rt.free_bytes(device),
                steps=len(m.session.variants[0].steps),
            )
        )
        sample(m, PROMPTS[0], 2, True)
    pairs = []
    n = 32 if compact or batched_history else 8
    references = [compare(models[1], path) for path in refs]
    for row in references:
        expected = [r["expected"] for r in row["results"]]
        if sample(models[1], row["ids"], len(expected), True)["tokens"] != expected:
            raise ValueError("Device greedy differs from CPU")
    for r in range(3):
        for j, ids in enumerate(PROMPTS):
            first = (r + j) % 2
            values = [None, None]
            for i in (first, 1 - first):
                values[i] = sample(models[i], ids, n, True)
            if (
                not (split_rms or batched_history)
                and values[0]["tokens"] == values[1]["tokens"]
                and values[0]["state"] != values[1]["state"]
            ):
                raise ValueError("State changed on an identical history")
            pairs.append(dict(first=first, original=values[0], scheduled=values[1]))
    cases = [
        check(
            models,
            tok.encode(t).ids,
            4,
            head_only=not (split_rms or batched_history),
            compact=compact,
        )
        for t in CASES
    ]
    return dict(
        device=device,
        n=n,
        specs=specs,
        pairs=pairs,
        cases=cases,
        compact=compact,
        references=references,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs=2)
    p.add_argument("tokenizer", type=Path)
    p.add_argument(
        "--split-rms",
        action="store_true",
        help="Compare the same package with and without striped RMSNorm",
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="Compare M11.14 and compact with striped RMSNorm and TE controls on both",
    )
    p.add_argument("--batched-history", action="store_true")
    p.add_argument("--refs", nargs="+", type=Path, default=[])
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument(
        "--half-history",
        action="store_true",
        help="Store DeltaNet keys and updates in FP16 (implies batched history, changes results)",
    )
    a = p.parse_args()
    before = rt.free_bytes(a.device)
    row = run(
        a.paths,
        a.tokenizer,
        a.device,
        split_rms=a.split_rms,
        compact=a.compact,
        batched_history=a.batched_history,
        half_history=a.half_history,
        refs=a.refs,
    )
    after = rt.free_bytes(a.device)
    if after != before:
        raise ValueError("Device memory changed")
    with a.o.open("x") as f:
        print(json.dumps(dict(row, free_before=before, free_after=after)), file=f)
