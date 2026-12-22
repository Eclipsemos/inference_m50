"""Isolate history rounding on CPU with the original BF16 Qwen weights.

Other operators use the Transformers FP32 implementation. This is a precision
experiment, not a simulation of TE quantization or a device correctness check.
"""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path

import numpy as np

from .qwen35_reference import load_model


def history(
    query,
    key,
    value,
    g,
    beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel,
    *,
    mode,
):
    import torch

    if (
        initial_state is not None
        or output_final_state
        or not use_qk_l2norm_in_kernel
        or query.shape != key.shape
        or key.shape != value.shape
        or key.shape[0] != 1
        or key.shape[2:] != (16, 128)
        or not 1 <= key.shape[1] <= 256
        or mode not in ("half", "vp", "residual")
    ):
        raise ValueError("Expected a full Qwen3.5-0.8B prefix and no cache")

    def norm(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    def rounded(x):
        return x.half().float()

    q, k = norm(query[0]), norm(key[0])
    keys = rounded(k)
    queries = torch.stack((k, q), dim=2)
    if mode == "half":
        scores = torch.einsum("thrd,shd->tshr", queries, keys)
    else:
        high = rounded(queries)
        scores = torch.einsum("thrd,shd->tshr", high, keys)
        if mode == "residual":
            scores += torch.einsum("thrd,shd->tshr", rounded(queries - high), keys)

    decay = g[0].exp()
    result = torch.empty_like(value)
    deltas = torch.empty_like(value[0])
    for t in range(len(q)):
        # For a row s<t, the running product includes decays s+1 through t.
        scales = decay[1 : t + 1].flip(0).cumprod(0).flip(0)
        coeff = scores[t, :t] * scales.unsqueeze(-1)
        pred, context = torch.einsum("shr,shd->rhd", coeff, deltas[:t])
        delta = (value[0, t] - pred) * beta[0, t, :, None]
        deltas[t] = rounded(delta)
        current = (q[t] * k[t]).sum(-1, keepdim=True)
        result[0, t] = (context + current * delta) * (128**-0.5)
    return result, None


def metrics(x, target):
    x, target = x.astype("d"), target.astype("d")
    if not (np.isfinite(x).all() and np.isfinite(target).all()):
        raise ValueError("Non-finite logits")
    error = x - target
    cosine = (x * target).sum(1) / (
        np.linalg.norm(x, axis=1) * np.linalg.norm(target, axis=1)
    )
    return dict(
        steps=len(x),
        matches=int((x.argmax(1) == target.argmax(1)).sum()),
        rmse_max=float(np.sqrt(np.mean(error**2, axis=1)).max()),
        cosine_min=float(cosine.min()),
        peak=float(np.abs(error).max()),
    )


def stress_tokens(path):
    """Build a mixed-language stress sequence from two measured ID histories."""
    trial = json.loads(path.read_text(encoding="utf8"))
    (compiled,) = [row for row in trial["trials"] if row["backend"] == "compiled"]
    records = compiled["samples"][:2]
    if len(records) != 2 or records[0]["ids"] == records[1]["ids"]:
        raise ValueError("Expected two distinct measured prompts")
    block = [token for row in records for token in row["ids"] + row["tokens"]]
    if not block or any(type(t) is not int or not 0 <= t < 248320 for t in block):
        raise ValueError("Invalid measured token history")
    return (block * (255 // len(block) + 1))[:256]


def run(root, refs, stress=None):
    import torch
    import transformers

    torch.set_num_threads(4)
    model = load_model(root)
    layers = [
        layer.linear_attn
        for layer in model.model.layers
        if hasattr(layer, "linear_attn")
    ]
    if len(layers) != 18:
        raise ValueError("Expected 18 DeltaNet layers")
    original = [a.chunk_gated_delta_rule for a in layers]
    samples = []

    def evaluate(ids, positions):
        tokens = torch.tensor([ids])
        scores = {}
        for name in ("original", "half", "vp", "residual"):
            for layer, fn in zip(layers, original, strict=True):
                layer.chunk_gated_delta_rule = (
                    fn if name == "original" else partial(history, mode=name)
                )
            scores[name] = (
                model(tokens, use_cache=False).logits[0, positions].numpy().copy()
            )
        return scores

    extended = None
    with torch.inference_mode():
        for path in refs:
            with np.load(path, allow_pickle=False) as ref:
                ids = ref["ids"].tolist()
                out = ref["generated"].tolist()
                target = ref["logits"]
            if (
                not ids
                or not out
                or target.shape != (len(out), 248320)
                or target.argmax(1).tolist() != out
            ):
                raise ValueError("Invalid golden reference")
            scores = evaluate(ids + out[:-1], slice(-len(out), None))
            baseline = metrics(scores["original"], target)
            if baseline["matches"] != len(out) or baseline["rmse_max"] > 1e-3:
                raise ValueError(f"Unexpected reference discrepancy {baseline}")
            samples.append(
                dict(
                    source=path.name,
                    prompt=len(ids),
                    golden={key: metrics(x, target) for key, x in scores.items()},
                    vs_half={
                        key: metrics(scores[key], scores["half"])
                        for key in ("vp", "residual")
                    },
                )
            )
        if stress:
            positions = [0, 1, 2] + [i for i in range(15, 256) if i % 16 in (0, 1, 15)]
            scores = evaluate(stress_tokens(stress), positions)
            extended = dict(
                source=stress.name,
                positions=positions,
                vs_original={
                    key: metrics(scores[key], scores["original"])
                    for key in ("half", "vp", "residual")
                },
                vs_half={
                    key: metrics(scores[key], scores["half"])
                    for key in ("vp", "residual")
                },
            )
    return dict(
        stress=extended,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        device="cpu",
        teacher_forcing=True,
        weights="BF16",
        samples=samples,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("refs", nargs="+", type=Path)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument(
        "--stress",
        type=Path,
        help="Replay two compiled ID histories from compare_m50 to position 255",
    )
    args = p.parse_args()
    row = run(args.root, args.refs, args.stress)
    with args.o.open("x", encoding="utf8") as f:
        print(json.dumps(row, allow_nan=False), file=f)
