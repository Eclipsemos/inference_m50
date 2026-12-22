"""Estimate linked decode costs by replaying selected operations in place."""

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
from .xh2_link import Linked, Segmented, _section, find_pairs

# Replaying convolution would shift its samples. Replay only kernels whose
# outputs for a given position do not depend on a previous call at that position.
GROUPS = {
    "main": ("tower",),
    "vocabulary": ("head",),
    "pack": ("qwen35_te_pack",),
    "reduce": ("qwen35_te_reduce", "qwen35_te_reduce_join"),
    "norm": ("qwen35_sum", "qwen35_scale", "qwen35_rms_pairs", "qwen35_qkv_norm"),
    "history": ("qwen35_history", "qwen35_vp_history"),
    "attention": ("qwen35_gqa_scores", "qwen35_gqa_values"),
    "activation": ("qwen35_te_swiglu", "parallel_swiglu", "parallel_sigmoid_mul"),
    "selection": ("qwen35_top",),
}


class Trace(Linked):
    def __init__(self, blobs, modules):
        super().__init__(blobs, modules)
        self.items = list(zip(blobs, modules, strict=True))


class SegmentedTrace(Segmented):
    def __init__(self, blobs, modules, **options):
        super().__init__(blobs, modules, **options)
        self.items = list(zip(blobs, modules, strict=True))
        self.pair_starts = set(find_pairs(blobs, modules, staged=True))

    def expanded(self, labels, group):
        # Preserve launch boundaries. Extra launches would add driver cost
        # and could split a paired projection or alter the shared code pool.
        matches = GROUPS[group]
        extra = 4
        offset = 0
        parts = []
        for original in self.parts:
            stop = offset + len(original.bindings)
            part = self.items[offset:stop]
            kinds = labels[offset:stop]
            if any(k in matches for k in kinds):
                pair_starts = {
                    i - offset for i in self.pair_starts if offset <= i < stop
                }
                expanded, expected = expand_pairs(
                    part, kinds, pair_starts, matches, extra
                )
                blobs, modules = map(list, zip(*expanded))
                actual = set(find_pairs(blobs, modules, staged=True))
                if actual != expected:
                    raise ValueError("Replay changed the paired projection schedule")
                parts.append(
                    Linked(
                        blobs,
                        modules,
                        dual=True,
                        staged=True,
                        reuse=True,
                        timeout_us=8_000_000 // len(self.parts),
                    )
                )
            else:
                parts.append(original)
            offset = stop
        if offset != len(self.items) or not any(k in matches for k in labels):
            raise ValueError("Unexpected segmented graph")
        return ReplayPlan(parts), extra


class ReplayPlan(Segmented):
    def __init__(self, parts):
        self.parts = parts
        self.launches = [p.launch for p in parts]


def expand_pairs(items, labels, starts, matches, extra):
    """Duplicate each paired operation as a unit, never its two halves separately."""
    if not items or len(items) != len(labels) or not 1 <= extra <= 16:
        raise ValueError("Invalid replay segment")
    if any(
        i < 0 or i + 1 >= len(items) or i + 1 in starts or labels[i] != labels[i + 1]
        for i in starts
    ):
        raise ValueError("Invalid replay pairs")
    out = []
    pairs = set()
    for i, label in enumerate(labels):
        if i - 1 in starts:
            continue
        for _ in range(1 + extra * int(label in matches)):
            if i in starts:
                pairs.add(len(out))
            out.extend(items[i : i + 1 + int(i in starts)])
    if len(out) > 4096:
        raise ValueError("Replay exceeds the link table")
    return out, pairs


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


def run(path, device, *, segmented=False):
    m = TextModel(
        parallel_attention(load(path)),
        device,
        chunk_size=4,
        linked=True,
        history=True,
        split_rms=True,
        te_controls=True,
        dual=segmented,
        fused_update=segmented,
        batched_history=segmented,
        staged=segmented,
        reuse_code=segmented,
        wide_io=segmented,
        grouped_attention=segmented,
        residual_sums=False,
        grouped_packs=False,
        stream_projections=False,
        packed_norm=False,
        projected_conv=False,
        packed_gate=False,
        packed_mlp=False,
        interleaved=segmented,
    )
    m.bind()
    m.greedy = Greedy(
        m.session,
        linker=SegmentedTrace if segmented else Trace,
        dual=segmented,
        reuse=segmented,
        staged=segmented,
    )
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
        if segmented:
            plan, extra = base.expanded(labels, group)
        else:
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
        segments=[len(p.bindings) for p in base.parts] if segmented else [],
        pairs=base.pairs,
        ids=prompt,
        generated=expected,
        state=state,
        positions=list(range(20, 28)),
        groups=rows,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument(
        "--segmented",
        action="store_true",
        help="Measure the M11.37 segmented schedule with batched history",
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    result = run(args.model, args.device, segmented=args.segmented)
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
