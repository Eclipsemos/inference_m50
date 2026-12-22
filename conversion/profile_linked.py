"""Estimate linked M11.24 decode costs by replaying selected operations in place."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from inference import xh2_runtime as rt
from .qwen35 import TextModel, load, parallel_attention
from .qwen35_greedy import Greedy
from .compare_m50 import PROMPTS
from .verify_fused import state_digests
from .xh2_link import Linked, _section

# Replaying convolution would shift its samples. Replay only kernels whose
# outputs for a given position do not depend on a previous call at that position.
GROUPS = {
    "main": ("tower",),
    "vocabulary": ("head",),
    "pack": ("qwen35_te_pack",),
    "reduce": ("qwen35_te_reduce", "qwen35_te_reduce_join"),
    "norm": ("qwen35_sum", "qwen35_scale", "qwen35_rms_pairs", "qwen35_qkv_norm"),
    "history": ("qwen35_history",),
    "attention": ("qwen35_gqa_scores", "qwen35_gqa_values"),
    "activation": ("qwen35_te_swiglu", "parallel_swiglu", "parallel_sigmoid_mul"),
    "selection": ("qwen35_top",),
}


class Trace(Linked):
    def __init__(self, blobs, modules):
        super().__init__(blobs, modules)
        self.items = list(zip(blobs, modules, strict=True))


def replay(items, labels, group):
    matches = GROUPS[group]
    count = sum(label in matches for label in labels)
    if not count or len(items) != len(labels):
        raise ValueError("Unexpected graph")
    extra = min(16, (4096 - len(items)) // count)
    if extra < 1:
        raise ValueError("Replay exceeds the link table")
    expanded = [
        item
        for item, label in zip(items, labels, strict=True)
        for _ in range(1 + extra * int(label in matches))
    ]
    return expanded, extra


def run(path, device):
    m = TextModel(
        parallel_attention(load(path)),
        device,
        chunk_size=4,
        linked=True,
        history=True,
        split_rms=True,
        te_controls=True,
        dual=False,
        fused_update=False,
        paired_conv=False,
        staged=False,
        reuse_code=False,
    )
    m.bind()
    m.greedy = Greedy(m.session, linker=Trace)
    base = m.greedy.linked
    steps = m.session.variants[0].steps

    @lru_cache(None)
    def name(data):
        return _section(data)[0]["name"]

    labels = []
    for i, (blob, mod) in enumerate(base.items):
        if mod.generated_te:
            labels.append(
                "head" if steps[i].outputs[0].startswith("logits.") else "tower"
            )
        else:
            labels.append(name(blob))
    counts = Counter(labels)
    prompt = PROMPTS[0]
    expected = list(m.generate(prompt, 24, device_greedy=True))

    def measure(plan):
        m.greedy.linked = plan
        m.reset()
        m.prefill(prompt + expected[:15])
        token = expected[15]
        times = []
        for want in expected[16:]:
            start = perf_counter_ns()
            token = m.next_token(token)
            times.append(perf_counter_ns() - start)
            if token != want:
                raise ValueError("Replay changed greedy output")
        return times, state_digests(m)

    baseline, state = measure(base)
    rows = []
    for group in GROUPS:
        items, extra = replay(base.items, labels, group)
        plan = Linked(*map(list, zip(*items)))
        times, cache = measure(plan)
        after, check = measure(base)
        if cache != state or check != state:
            raise ValueError("Replay changed cache")
        delta = [
            (t - (a + b) / 2) / extra
            for t, a, b in zip(times, baseline, after, strict=True)
        ]
        row = dict(
            group=group,
            extra=extra,
            baseline=baseline,
            after=after,
            repeated=times,
            median_ns=median(delta),
        )
        rows.append(row)
        print(group, row["median_ns"] / 1e6, flush=True)
        del plan
        baseline = after
    return dict(
        counts=counts,
        ids=prompt,
        generated=expected,
        state=state,
        positions=list(range(20, 28)),
        groups=rows,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    result = run(args.model, args.device)
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(
                dict(result, device=args.device, free_before=before, free_after=after)
            ),
            file=f,
        )
