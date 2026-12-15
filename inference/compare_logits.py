"""Compare first-token scores for identical prompts on HMONNX or XH2."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np


def compare(expected, actual):
    a, b = (np.asarray(x, dtype=np.float64) for x in (expected, actual))
    if a.ndim != 1 or a.size < 3 or a.shape != b.shape:
        raise ValueError(f"Incompatible logit shapes {a.shape}, {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite logits")
    ref = int(a.argmax())
    return dict(
        top1_match=ref == int(b.argmax()),
        reference_id=ref,
        reference_rank=1 + int(np.count_nonzero(b > b[ref])),
        reference_logit=float(a[ref]),
        actual_logit_at_reference=float(b[ref]),
        top3=np.argsort(-b, kind="stable")[:3].tolist(),
        rmse=float(np.sqrt(np.mean((a - b) ** 2))),
        max_abs=float(np.abs(a - b).max()),
    )


def run(reference, candidate, device):
    results = []
    with ExitStack() as stack:
        scores = stack.enter_context(np.load(reference, allow_pickle=False))
        n = len(scores.files) // 2
        keys = {f"{k}_{i}" for i in range(n) for k in ("ids", "logits")}
        if not n or set(scores.files) != keys:
            raise ValueError("Incomplete reference")
        if candidate.suffix == ".gguf":
            from engine import QwenEngine
            from houmo_gguf import HoumoGGUF

            model = HoumoGGUF(candidate)
            engine = QwenEngine(model, device, mtp=False)
            other = None
        else:
            other = stack.enter_context(np.load(candidate, allow_pickle=False))
            if set(other.files) != keys:
                raise ValueError("Case count mismatch")
        for i in range(n):
            ids = scores[f"ids_{i}"]
            if ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu":
                raise ValueError("Invalid prompt IDs")
            if other is not None:
                if not np.array_equal(ids, other[f"ids_{i}"]):
                    raise ValueError(f"Different prompt IDs for case {i + 1}")
                actual = other[f"logits_{i}"]
            else:
                if (
                    ids.size >= engine.context
                    or ids.min() < 0
                    or ids.max() >= len(model.embedding)
                ):
                    raise ValueError(f"Prompt incompatible with model for case {i + 1}")
                actual, _ = engine._prompt(ids.tolist(), cache=False, visual=None)
            stats = compare(scores[f"logits_{i}"], actual)
            results.append(dict(case=i + 1, length=len(ids), **stats))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="HMONNX first-token NPZ")
    parser.add_argument("candidate", type=Path, help="XH2 GGUF or second NPZ")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    results = run(args.reference, args.candidate, args.device)
    print(json.dumps(results, indent=2))
    if not all(row["top1_match"] for row in results):
        raise SystemExit(1)
