"""Compare greedy linker variants with the same M50 code and IO addresses."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path

import numpy as np

from inference import xh2_runtime as rt
from .compare_m50 import PROMPTS, sha
from .profile_groups import ProfilePlan
from .qwen35 import TextModel, load, parallel_attention
from .qwen35_greedy import Greedy
from .verify_greedy import sample


def _read(region):
    data = np.empty(region.size, np.uint8)
    region.copy_to_host(data)
    return data


class SharedCode:
    """Single-threaded benchmark only. Keep both synchronous plans alive."""

    def __init__(self, left, right):
        self.plan = left
        self.slots = []
        self.launches = [[], []]
        for a, b in zip(left.parts, right.parts, strict=True):
            if (
                a.device is not b.device
                or a.workspace is not b.workspace
                or a.cycles is not None
                or b.cycles is not None
                or not all(
                    m is n and u is v
                    for (m, u), (n, v) in zip(a.bindings, b.bindings, strict=True)
                )
                or not np.array_equal(_read(a.io), _read(b.io))
            ):
                raise ValueError("Expected identical bindings and no cycle tracing")
            images = [_read(part.launch.code) for part in (a, b)]
            if np.array_equal(*images):
                for group in self.launches:
                    group.append(a.launch)
                continue
            region = a.device.allocate(max(image.size for image in images))
            self.slots.append((region, images))
            packet = rt.parameters(
                a.bindings[0][0].sched.ipu,
                a.workspace.ipu if a.workspace else 0,
                a.io.ipu,
                len(a.bindings),
                0,
                0,
            )
            for group, image in zip(self.launches, images, strict=True):
                group.append(
                    rt.driver.Launch(
                        region.slice(0, image.size),
                        packet,
                        2,
                        8_000_000 // len(left.parts),
                    )
                )

    @contextmanager
    def use(self, index):
        # No in-flight launches. Write only our private scratch, outside the timer.
        if index not in (0, 1):
            raise ValueError("Expected plan 0 or 1")
        for region, images in self.slots:
            image = images[index]
            view = region.slice(0, image.size)
            view.copy_from_host(image)
            np.testing.assert_array_equal(_read(view), image)
        previous = self.plan.launches
        self.plan.launches = self.launches[index]
        try:
            yield
        finally:
            self.plan.launches = previous


def _check_decode(reference, actual, r, j, comparison):
    if (
        reference["tokens"] == actual["tokens"]
        and reference["state"] == actual["state"]
    ):
        return
    left, right = reference["tokens"], actual["tokens"]
    details = []
    if left != right:
        position = next(
            (i for i, (a, b) in enumerate(zip(left, right), 1) if a != b),
            min(len(left), len(right)) + 1,
        )
        details.append(f"first differing token {position}")
    x, y = reference["state"], actual["state"]
    if x != y:
        changed = sorted(
            k for k in x.keys() | y.keys() if k not in x or k not in y or x[k] != y[k]
        )
        details.append("changed state " + ", ".join(changed))
    raise ValueError(
        f"Decode mismatch at round {r}, prompt {j} ({comparison}) " + ", ".join(details)
    )


def measure(model, candidate, rounds, count):
    plan = model.greedy.linked
    shared = SharedCode(plan, candidate)
    pairs = []
    references = {}
    for r in range(rounds):
        for j, ids in enumerate(PROMPTS):
            first = (r + j) % 2
            values = [None, None]
            for i in (first, 1 - first):
                with shared.use(i):
                    try:
                        values[i] = sample(model, ids, count, True)
                    except TimeoutError as exc:
                        name = "scheduled" if i else "original"
                        raise TimeoutError(
                            f"Decode timeout at round {r}, prompt {j}, "
                            f"{name}, model position {model.position}"
                        ) from exc
            a, b = values
            # A pair can agree even when both drifted since the first round.
            if r:
                _check_decode(references[j], a, r, j, "original vs round 0")
            _check_decode(a, b, r, j, "original vs scheduled")
            references.setdefault(j, a)
            pairs.append(dict(original=a, scheduled=b, first=first))
            print(
                r,
                j,
                *[round((count - 1) / sum(t["seconds"][1:]), 3) for t in values],
                flush=True,
            )
    return dict(
        rounds=rounds,
        n=count,
        pairs=pairs,
        bindings=len(plan.blobs),
        same_bindings=True,
        shared_slots=len(shared.slots),
        code_bytes=[[p.launch.code.size for p in z.parts] for z in (plan, candidate)],
    )


def benchmark(
    path,
    device,
    rounds,
    count,
    control,
    *,
    pair_streams=False,
    packed_qk=False,
    local_residuals=False,
    local_values=False,
    local_gates=False,
    compact_mlp=False,
    overlap_history=False,
    alternate_reads=False,
    merge_vocab=False,
):
    model = TextModel(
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
        vp_update=True,
        vp_attention=True,
        packed_inputs=True,
        overlap=True,
        early_vp=True,
        ring_conv=True,
        scaled_linear=compact_mlp or overlap_history or alternate_reads or merge_vocab,
    )
    if (
        rounds < 2
        or rounds % 2
        or count < 2
        or max(map(len, PROMPTS)) + count - 1 > model.capacity
    ):
        raise ValueError(
            "Use an even number of rounds and at least two tokens within model capacity"
        )
    model.bind()

    model.greedy = Greedy(
        model.session,
        linker=partial(
            ProfilePlan,
            stream_pairs=not pair_streams,
            overlap_history=not overlap_history,
            local_residuals=not local_residuals,
            local_values=not (local_values or packed_qk),
            local_gates=not (local_gates or local_values or packed_qk),
        ),
        dual=True,
        reuse=True,
        staged=True,
        indexed=True,
        stream_projections=True,
        stream_mlp=True,
        trim_mlp=True,
        overlap=True,
        packed_qk=not packed_qk,
        alternate_reads=merge_vocab,
    )
    p = model.greedy.linked
    if merge_vocab:
        if not p.options.get("alternate_reads"):
            raise ValueError("Expected the scaled linear decoder with alternate reads")
        candidate = ProfilePlan(p.blobs, p.modules, **dict(p.options, merge_vocab=True))
        starts = [part.vocab_pairs for part in candidate.parts]
        if sum(map(len, starts)) != 6:
            raise ValueError("Expected six pairs of vocabulary shards")
        result = measure(model, candidate, rounds, count)
        if result["shared_slots"] != 1:
            raise ValueError("Expected only the vocabulary segment to change")
        return dict(result, starts=starts)
    if alternate_reads:
        if not p.options.get("compact_mlp"):
            raise ValueError("Expected a decoder with compact MLP tails")
        options = dict(p.options, alternate_reads=True)
        candidate = ProfilePlan(p.blobs, p.modules, **options)
        result = measure(model, candidate, rounds, count)
        if not result["shared_slots"]:
            raise ValueError("No alternate weight reads were selected")
        return result
    if compact_mlp:
        if not p.options.get("compact_mlp"):
            raise ValueError("Expected a decoder with compact MLP tails")
        # The production binding is the candidate. SharedCode swaps the
        # launches on the live decoder, so install the reference there first.
        model.greedy.linked = ProfilePlan(
            p.blobs, p.modules, **dict(p.options, compact_mlp=False)
        )
        result = measure(model, p, rounds, count)
        if not result["shared_slots"]:
            raise ValueError("No compact MLP stream was selected")
        return result
    options = dict(
        p.options,
        share_selection=not (
            control
            or pair_streams
            or packed_qk
            or local_residuals
            or local_values
            or local_gates
            or overlap_history
        ),
    )
    if overlap_history:
        options["overlap_history"] = True
    if pair_streams:
        options["stream_pairs"] = True
    if local_residuals:
        options["local_residuals"] = True
    if local_values:
        options["local_values"] = True
    if local_gates:
        options["local_gates"] = True
    blobs = list(p.blobs)
    if packed_qk:
        from .qwen35_greedy import pack_queries

        if pack_queries(model.session.variants[0].steps, blobs) != 18:
            raise ValueError("Expected 18 eligible VP history kernels")
    candidate = ProfilePlan(blobs, p.modules, **options)
    result = measure(model, candidate, rounds, count)
    if bool(result["shared_slots"]) == control:
        raise ValueError("Unexpected code difference or no eligible projection group")
    if pair_streams:
        result["starts"] = [sorted(part.pair_streams) for part in candidate.parts]
    if local_residuals:
        result["starts"] = [part.local_residuals for part in candidate.parts]
    if local_values:
        result["starts"] = [part.local_values for part in candidate.parts]
    if local_gates:
        result["starts"] = [part.local_gates for part in candidate.parts]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--tokens", type=int, default=32)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--merge-vocab",
        action="store_true",
        help="Test two adjacent paired vocabulary shards per projection stream",
    )
    variant.add_argument(
        "--alternate-reads",
        action="store_true",
        help="Alternate early weight reads between cores on scaled linear projections",
    )
    variant.add_argument(
        "--overlap-history",
        action="store_true",
        help="Compute the historical convolution terms during QKV projection with scaled linear weights",
    )
    variant.add_argument(
        "--compact-mlp",
        action="store_true",
        help="Compare two separate reads against contiguous MLP tails with scaled linear weights",
    )
    variant.add_argument(
        "--pair-streams",
        action="store_true",
        help="Compare independent pairs against buffered pairs of 1024-column projections",
    )
    variant.add_argument(
        "--local-residuals",
        action="store_true",
        help="Keep residual stripes on the private stack until RMS packing",
    )
    variant.add_argument(
        "--local-gates",
        action="store_true",
        help="Reuse the local history result in normalized gating",
    )
    variant.add_argument(
        "--local-values",
        action="store_true",
        help="Keep convolution V on the private stack until history update",
    )
    variant.add_argument(
        "--packed-qk",
        action="store_true",
        help="Pack FP16 history queries in the normalized convolution",
    )
    variant.add_argument(
        "--control",
        action="store_true",
        help="Compare identical code instead of sharing selection routines",
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    digest = sha(args.program)
    before = rt.free_bytes(args.device)
    data = benchmark(
        args.program,
        args.device,
        args.rounds,
        args.tokens,
        args.control,
        pair_streams=args.pair_streams,
        packed_qk=args.packed_qk,
        local_residuals=args.local_residuals,
        local_values=args.local_values,
        local_gates=args.local_gates,
        compact_mlp=args.compact_mlp,
        overlap_history=args.overlap_history,
        alternate_reads=args.alternate_reads,
        merge_vocab=args.merge_vocab,
    )
    after = rt.free_bytes(args.device)
    if before != after:
        raise RuntimeError("Device memory changed")
    with args.output.open("x", encoding="utf8") as f:
        print(
            json.dumps(
                dict(
                    device=args.device,
                    chunk=4,
                    device_greedy=True,
                    share_selection=not (
                        args.control
                        or args.compact_mlp
                        or args.merge_vocab
                        or args.alternate_reads
                        or args.overlap_history
                        or args.pair_streams
                        or args.packed_qk
                        or args.local_residuals
                        or args.local_values
                        or args.local_gates
                    ),
                    compare_packed_qk=args.packed_qk,
                    compare_local_residuals=args.local_residuals,
                    compare_local_values=args.local_values,
                    compare_local_gates=args.local_gates,
                    compare_pair_streams=args.pair_streams,
                    compare_compact_mlp=args.compact_mlp,
                    compare_overlap_history=args.overlap_history,
                    compare_alternate_reads=args.alternate_reads,
                    compare_merge_vocab=args.merge_vocab,
                    program_sha256=digest,
                    free_before=before,
                    free_after=after,
                    **data,
                )
            ),
            file=f,
        )
