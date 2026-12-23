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
    "mlp_pack": ("mlp_pack",),
    "gate_pack": ("gate_pack",),
    "scale_pack": ("scale_pack",),
    "controls": ("qwen35_controls",),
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
        self.streamed = options.get("stream_projections", False)
        self.pair_starts = set(find_pairs(blobs, modules, staged=True))

    def expanded(self, labels, group):
        # Preserve launch boundaries. Extra launches would add driver cost
        # and could split a paired projection or alter the shared code pool.
        matches = GROUPS[group]
        extra = 4
        if self.streamed:
            # Repeat small groups enough times to separate their marginal
            # cost from launch jitter. Keep wide products in short segments.
            extra = {"controls": 4, "pack": 8, "selection": 2}.get(group, 1)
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
                expanded, expected, streams = expand_groups(
                    part, kinds, pair_starts, original.streams, matches, extra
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
                        stream_projections=self.streamed,
                        stream_mlp=self.streamed,
                        timeout_us=8_000_000 // len(self.parts),
                    )
                )
                if parts[-1].streams != streams:
                    raise ValueError("Replay changed the projection streams")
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


def expand_groups(items, labels, starts, streams, matches, extra):
    """Replay whole streams and pairs without splitting a shared activation."""
    if not items or len(items) != len(labels) or not 1 <= extra <= 16:
        raise ValueError("Invalid replay segment")
    if starts.intersection(streams):
        raise ValueError("Overlapping replay groups")
    widths = {**dict.fromkeys(starts, 2), **streams}
    end = 0
    for i, n in sorted(widths.items()):
        if (
            i < end
            or n not in (2, 4, 8)
            or i + n > len(items)
            or len(set(labels[i : i + n])) != 1
        ):
            raise ValueError("Invalid replay group")
        end = i + n
    out = []
    pairs = set()
    groups = {}
    i = 0
    while i < len(items):
        n = widths.get(i, 1)
        copies = 1 + extra * int(labels[i] in matches)
        if len(out) + copies * n > 4096:
            raise ValueError("Replay exceeds the link table")
        for _ in range(copies):
            if i in starts:
                pairs.add(len(out))
            if i in streams:
                groups[len(out)] = n
            out.extend(items[i : i + n])
        i += n
    return out, pairs, groups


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


def run(
    path, device, *, segmented=False, vp_history=False, vp_update=False, position=20
):
    prompt = PROMPTS[0]
    if not len(prompt) <= position <= 240:
        raise ValueError("Expected a starting position within the 256-token cache")
    vp_history = vp_history or vp_update
    segmented = segmented or vp_history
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
        residual_sums=vp_history,
        grouped_packs=vp_history,
        stream_projections=vp_history,
        packed_norm=vp_history,
        projected_conv=vp_history,
        packed_gate=vp_history,
        packed_mlp=vp_history,
        half_history=vp_history,
        vp_history=vp_history,
        vp_update=vp_update,
        interleaved=segmented,
    )
    m.bind()
    m.greedy = Greedy(
        m.session,
        linker=SegmentedTrace if segmented else Trace,
        tiled_capacity=m.tiled_scores,
        dual=segmented,
        reuse=segmented,
        stream_projections=vp_history,
        stream_mlp=vp_history,
        staged=segmented,
    )
    base = m.greedy.linked
    tiled = m.greedy.tiled
    steps = m.session.variants[0].steps

    @lru_cache(None)
    def name(data):
        return _section(data)[0]["name"]

    fused = {}
    if vp_history:
        from .qwen35_mlp import mlp_pack
        from .qwen35_gate import gate_pack
        from .qwen35_rms import scale_pack

        fused = {
            mlp_pack(): "mlp_pack",
            gate_pack("swiglu"): "gate_pack",
            gate_pack("sigmoid_mul"): "gate_pack",
            scale_pack(): "scale_pack",
        }
    labels = []
    for i, (blob, mod) in enumerate(base.items):
        if mod.generated_te:
            labels.append(
                "head" if steps[i].outputs[0].startswith("logits.") else "tower"
            )
        else:
            labels.append(fused.get(blob) or name(blob))
    counts = Counter(labels)
    # Save the exact cache immediately before the timed window. Repeated
    # prefills can cost more than the experiment and change its initial state.
    offset = position - len(prompt) + 1
    width = 16 if vp_history else 8
    expected = list(m.generate(prompt, offset, device_greedy=True))
    if m.position != position:
        raise ValueError("Unexpected prefix length")
    saved = {k: m.session.state[k].clone() for k in m.session.variants[0].plan["cache"]}
    token = expected[-1]
    for _ in range(width):
        token = m.next_token(token)
        expected.append(token)
    reference = state_digests(m)

    def measure(plan, wide):
        m.greedy.linked = plan
        m.greedy.tiled = wide
        for key, value in saved.items():
            value.copy_to(m.session.state[key])
        m.position = position
        token = expected[offset - 1]
        times = []
        for want in expected[offset:]:
            start = perf_counter_ns()
            token = m.next_token(token)
            times.append(perf_counter_ns() - start)
            if token != want:
                raise ValueError("Replay changed greedy output")
        return times, state_digests(m)

    baseline, state = measure(base, tiled)
    if state != reference:
        raise ValueError("Restoring the saved cache changed the baseline")
    rows = []
    for group, matches in GROUPS.items():
        if not any(counts[k] for k in matches):
            continue
        wide = None
        if segmented:
            plan, extra = base.expanded(labels, group)
            if tiled is not None:
                wide, other = tiled.expanded(labels, group)
                if extra != other:
                    raise ValueError("Different replay counts across decode plans")
        else:
            items, extra = replay(base.items, labels, group)
            plan = Linked(*map(list, zip(*items)))
        times, cache = measure(plan, wide)
        after, check = measure(base, tiled)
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
        del plan, wide
        baseline = after
    return dict(
        counts=counts,
        segments=[len(p.bindings) for p in base.parts] if segmented else [],
        pairs=base.pairs,
        streams=[p.streams for p in base.parts] if segmented else [],
        vp_history=vp_history,
        vp_update=vp_update,
        tiled_positions=[
            p for p in range(position, position + width) if m.greedy.plan(p) is tiled
        ],
        ids=prompt,
        generated=expected,
        state=state,
        positions=list(range(position, position + width)),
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
    p.add_argument(
        "--vp-history",
        action="store_true",
        help="Profile segmented VP decode with fused packs and shared projection streams",
    )
    p.add_argument("--position", type=int, default=20)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument(
        "--vp-update",
        action="store_true",
        help="Experimental weighted histories (capacity 256). Profiling can trigger driver timeouts and card resets.",
    )
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    result = run(
        args.model,
        args.device,
        segmented=args.segmented,
        vp_history=args.vp_history,
        vp_update=args.vp_update,
        position=args.position,
    )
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
