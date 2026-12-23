"""Replay paired M50 decodes with identical inputs after a greedy divergence."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from inference import xh2_runtime as rt
from .qwen35 import TextModel, load, parallel_attention, VOCAB
from .compare_m50 import PROMPTS
from .verify_qwen35 import compare


def reference(root, source):
    """Keep only the top two CPU scores per position for the on-board test."""
    import torch
    from .qwen35_reference import load_model

    torch.set_num_threads(4)
    model = load_model(root)
    rows = []
    for ids, pair in zip(PROMPTS, source["pairs"][: len(PROMPTS)], strict=True):
        row = pair["original"]
        tokens = row["tokens"]
        if (
            row["ids"] != ids
            or len(tokens) != source["n"]
            or len(tokens) + len(ids) - 1 > 256
        ):
            raise ValueError("Unexpected baseline history")
        with torch.inference_mode():
            x = torch.tensor([ids + tokens[:-1]])
            y = model(x, use_cache=False).logits[0, -len(tokens) :]
            if not torch.isfinite(y).all():
                raise ValueError("Nonfinite reference")
            score, top = y.topk(2, dim=-1)
        rows.append(
            dict(ids=ids, tokens=tokens, top=top.tolist(), scores=score.tolist())
        )
    return dict(teacher_forcing=True, source="BF16", rows=rows)


def replay(model, row, *, full=False):
    ids = row["ids"]
    inputs = [ids[-1], *row["tokens"][:-1]]
    model.reset()
    model.prefill(ids[:-1])
    tokens = []
    seconds = []
    scores = []
    for step, x in enumerate(inputs):
        start = perf_counter()
        if full:
            y = model.forward(x)
            if y.shape != (VOCAB,) or not np.isfinite(y).all():
                raise ValueError("Invalid device scores")
            tokens.append(int(y.argmax()))
            scores.append(y[row["top"][step]].tolist())
        else:
            try:
                tokens.append(model.next_token(x))
            except TimeoutError as e:
                raise TimeoutError(
                    f"Greedy timeout at step {step}, position {model.position}"
                ) from e
        seconds.append(perf_counter() - start)
    misses = [
        i
        for i, (t, top) in enumerate(zip(tokens, row["top"], strict=True))
        if t != top[0]
    ]
    return dict(tokens=tokens, seconds=seconds, misses=misses, scores=scores)


def run(path, device, data, refs, rounds, *, vp_attention=False):
    if rounds < 1 or [r["ids"] for r in data["rows"]] != list(PROMPTS):
        raise ValueError("Expected both reference prompts and at least one round")
    models = []
    reference_checks = []
    for update in (False, True):
        m = TextModel(
            parallel_attention(load(path)),
            device,
            chunk_size=4,
            linked=True,
            history=True,
            split_rms=True,
            te_controls=True,
            batched_history=True,
            half_history=True,
            vp_history=True,
            vp_update=update,
            vp_attention=update and vp_attention,
        )
        m.bind()
        m.bind_greedy()
        models.append(m)
        reference_checks.append([compare(m, ref) for ref in refs])
    full = []
    pairs = []
    for row in data["rows"]:
        full.append([replay(m, row, full=True) for m in models])
        print("Full scores", row["ids"], [v["misses"] for v in full[-1]], flush=True)
    for r in range(rounds):
        for j, row in enumerate(data["rows"]):
            first = (r + j) % 2
            results = [None, None]
            for i in (first, 1 - first):
                print("Replay", r, j, "vp_update", bool(i), flush=True)
                results[i] = replay(models[i], row)
                if results[i]["tokens"] != full[j][i]["tokens"]:
                    raise ValueError(
                        "Greedy and full scores disagree on identical inputs"
                    )
            if results[0]["tokens"] != row["tokens"]:
                raise ValueError("Could not reproduce baseline")
            print(r, j, [v["misses"] for v in results], flush=True)
            pairs.append(
                dict(prompt=j, first=first, original=results[0], scheduled=results[1])
            )
    return dict(
        device=device,
        vp_attention=vp_attention,
        rounds=rounds,
        reference=reference_checks,
        full=full,
        pairs=pairs,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument(
        "--vp-attention",
        action="store_true",
        help="Enable VP grouped attention alongside the weighted update for the candidate",
    )
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--refs", type=Path, nargs="+")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.source.read_text(encoding="utf8"))
    if args.cpu:
        result = reference(args.model, data)
    else:
        if not args.refs:
            p.error("Supply CPU references with --refs")
        before = rt.free_bytes(args.device)
        result = run(
            args.model,
            args.device,
            data,
            args.refs,
            args.rounds,
            vp_attention=args.vp_attention,
        )
        if before != rt.free_bytes(args.device):
            raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(result, separators=(",", ":")), file=f)
