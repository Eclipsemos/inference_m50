"""Evaluate recorded paired XH2 decisions on their original forced histories."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .qwen35_reference import load_model


def history(case):
    ids = case["ids"]
    original = [r["original"] for r in case["results"]]
    candidate = [r["scheduled"] for r in case["results"]]
    if (
        not ids
        or not original
        or any(
            type(t) is not int or not 0 <= t < 248320
            for t in ids + original + candidate
        )
    ):
        raise ValueError("Invalid 0.8B token history")
    return ids, original, candidate


def verify(root, cases):
    import torch
    import transformers

    if not cases:
        raise ValueError("No measured cases")
    model = load_model(root)
    rows = []
    with torch.inference_mode():
        for case in cases:
            ids, forced, candidate = history(case)
            tokens = torch.tensor([ids + forced[:-1]])
            logits = model(tokens, use_cache=False).logits[0, -len(forced) :].numpy()
            if logits.shape != (len(forced), 248320) or not np.isfinite(logits).all():
                raise ValueError("Invalid reference logits")
            index = np.arange(len(forced))
            rows.append(
                dict(
                    ids=ids,
                    forced=forced,
                    bf16=logits.argmax(-1).tolist(),
                    candidate=candidate,
                    original_scores=logits[index, forced].tolist(),
                    candidate_scores=logits[index, candidate].tolist(),
                )
            )
    return dict(
        torch=torch.__version__, transformers=transformers.__version__, samples=rows
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    result = verify(
        args.root, json.loads(args.trial.read_text(encoding="utf8"))["cases"]
    )
    with args.o.open("x", encoding="utf8") as out:
        print(json.dumps(result), file=out)
