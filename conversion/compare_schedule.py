"""Compare two Qwen schedules on one card. VP mode also checks CPU references."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from inference import xh2_runtime as rt
from .block import launch_groups
from .qwen35 import TextModel, parallel_attention, load, TABLE
from .qwen35_schedule import schedule
from .verify_fused import state_digests
from .verify_qwen35 import compare
from .compare_m50 import PROMPTS


def sample(model, ids, n):
    model.reset()
    token = ids[-1]
    times = []
    tokens = []
    scores = sha256()
    start = perf_counter()
    model.prefill(ids[:-1])
    for _ in range(n):
        y = model.forward(token)
        if not np.isfinite(y).all():
            raise ValueError("Non-finite logits")
        token = int(y.argmax())
        times.append(perf_counter() - start)
        scores.update(y.tobytes())
        tokens.append(token)
        start = perf_counter()
    return dict(
        ids=ids,
        tokens=tokens,
        seconds=times,
        logits=scores.hexdigest(),
        state=state_digests(model),
    )


def run(
    paths,
    device,
    chunk,
    rounds,
    n,
    refs=(),
    *,
    cold_baseline=False,
    linked=False,
    pairs_only=False,
    layout=False,
    wide=False,
    pin=False,
    linear_wide=False,
    link_prefill=False,
    strided=False,
    history=False,
    wide_pack=False,
    split_rms=False,
    shared_scores=False,
    burst=False,
    shared_dots=False,
    history_columns=False,
    wide_swiglu=False,
    wide_norm=False,
    dual=False,
    fused_update=False,
    reuse_code=False,
    cache_checks=False,
    paired_conv=False,
    staged=False,
    wide_io=False,
    wide_history=False,
    interleaved=False,
    grouped_attention=False,
    residual_sums=False,
    grouped_packs=False,
    stream_projections=False,
    stream_mlp=False,
    packed_norm=False,
    projected_conv=False,
    packed_gate=False,
    packed_mlp=False,
    vp_history=False,
    tiled_scores=False,
    vp_attention=False,
    trim_mlp=False,
    packed_inputs=False,
    indexed=False,
    row_head=False,
    device_greedy=False,
):
    same_attention = trim_mlp or packed_inputs or indexed or row_head
    if same_attention:
        if (
            sum(
                (trim_mlp, packed_inputs, indexed, row_head, vp_attention, tiled_scores)
            )
            != 1
            or not device_greedy
        ):
            raise ValueError(
                "Select one schedule change with --device-greedy. Both paths use VP attention"
            )
        vp_history = True
    if vp_attention:
        from .qwen35_vp_gqa import START

        if tiled_scores or not device_greedy:
            raise ValueError(
                "VP attention comparison requires --device-greedy and excludes --tiled-scores"
            )
        if any(len(ids) + n - 2 < START for ids in PROMPTS):
            raise ValueError(
                "Increase --tokens to exercise VP attention on both prompts"
            )
        vp_history = True
    if tiled_scores and not (vp_history and device_greedy):
        raise ValueError(
            "Tiled score comparison requires --vp-history and --device-greedy"
        )
    if tiled_scores:
        from .qwen35_scores import TILE_POSITION

        if any(len(ids) + n - 2 < TILE_POSITION for ids in PROMPTS):
            raise ValueError(
                "Increase --tokens to exercise tiled attention on both prompts"
            )
    if vp_history and not refs:
        raise ValueError("VP history comparison requires CPU references")
    half = packed_norm or projected_conv or packed_gate or packed_mlp or vp_history
    streamed = stream_projections or stream_mlp or half
    packed = grouped_packs or streamed
    if (residual_sums or packed) and not split_rms:
        raise ValueError("Fused residuals require --split-rms")
    grouped = grouped_attention or residual_sums or packed
    activated = interleaved or grouped
    batched = wide_io or wide_history or activated
    if batched and not history:
        raise ValueError("Batched comparison requires --history")
    if (shared_dots or history_columns or fused_update) and not history:
        raise ValueError("Shared dots require --history")
    comparisons = (
        wide_pack,
        shared_scores,
        burst,
        shared_dots,
        history_columns,
        wide_swiglu,
        wide_norm,
        dual,
        fused_update,
        reuse_code,
        cache_checks,
        paired_conv,
        staged,
        wide_io,
        wide_history,
        interleaved,
        grouped_attention,
        residual_sums,
        grouped_packs,
        stream_projections,
        stream_mlp,
        packed_norm,
        projected_conv,
        packed_gate,
        packed_mlp,
        vp_history,
    )
    if device_greedy and not half:
        raise ValueError("Device selection comparison requires packed normalization")
    if sum(comparisons) > 1:
        raise ValueError("Compare one change at a time")
    paired_run = any(comparisons)
    if paired_run and (paths[1] is None or paths[0].resolve() != paths[1].resolve()):
        raise ValueError("Comparison requires the same package twice")
    link_prefill = link_prefill or strided or paired_run
    if history and not link_prefill:
        raise ValueError("History comparison requires linked prefill")
    layout = layout or wide or pin or linear_wide or link_prefill
    if n < 2 or rounds < 2:
        raise ValueError("Expected at least two tokens and rounds")
    models = []
    specs = []
    for path in paths:
        before = rt.free_bytes(device)
        programs = (
            schedule(models[0].session.variants)
            if path is None
            else parallel_attention(load(path))
        )
        p = programs[0]
        # Reproduce earlier comparisons without silently enabling later changes.
        checked = cache_checks or paired_conv or staged or batched
        current = dual or fused_update or reuse_code or checked
        latest_history = history and (wide_swiglu or wide_norm or current)
        variants = dict(
            shared_dots=latest_history
            or history_columns
            or (shared_dots and bool(models)),
            history_columns=latest_history or (history_columns and bool(models)),
            wide_swiglu=current or wide_norm or (wide_swiglu and bool(models)),
            wide_norm=current or (wide_norm and bool(models)),
            te_controls=current,
            dual=checked or reuse_code or fused_update or (dual and bool(models)),
            fused_update=checked or reuse_code or (fused_update and bool(models)),
            reuse_code=checked or (reuse_code and bool(models)),
            paired_conv=paired_conv and bool(models),
            staged=batched or (staged and bool(models)),
            batched_history=batched,
            wide_io=activated or wide_history or (wide_io and bool(models)),
            wide_history=activated or (wide_history and bool(models)),
            interleaved=grouped or (interleaved and bool(models)),
            grouped_attention=packed
            or residual_sums
            or (grouped_attention and bool(models)),
            residual_sums=packed or (residual_sums and bool(models)),
            grouped_packs=streamed or (grouped_packs and bool(models)),
            stream_projections=half
            or stream_mlp
            or (stream_projections and bool(models)),
            stream_mlp=half or (stream_mlp and bool(models)),
            half_history=half,
            vp_history=vp_history
            and (same_attention or vp_attention or tiled_scores or bool(models)),
            vp_update=vp_attention or same_attention,
            vp_attention=same_attention or (vp_attention and bool(models)),
            trim_mlp=row_head
            or indexed
            or packed_inputs
            or (trim_mlp and bool(models)),
            packed_inputs=row_head or indexed or (packed_inputs and bool(models)),
            indexed=row_head or (indexed and bool(models)),
            row_head=row_head and bool(models),
            tiled_scores=(vp_attention and not models)
            or (tiled_scores and bool(models)),
            packed_norm=vp_history
            or packed_mlp
            or packed_gate
            or projected_conv
            or (packed_norm and bool(models)),
            projected_conv=vp_history
            or packed_mlp
            or packed_gate
            or (projected_conv and bool(models)),
            packed_gate=vp_history or packed_mlp or (packed_gate and bool(models)),
            packed_mlp=vp_history or (packed_mlp and bool(models)),
        )
        model = TextModel(
            programs,
            device,
            chunk_size=chunk,
            linked=layout or pairs_only or (bool(models) and linked),
            paired=layout or (bool(models) and pairs_only),
            wide=link_prefill or linear_wide or pin or (bool(models) and wide),
            resident=link_prefill or linear_wide or (pin and bool(models)),
            linear_wide=link_prefill or (linear_wide and bool(models)),
            link_prefill=paired_run or strided or (link_prefill and bool(models)),
            strided=paired_run or (strided and bool(models)),
            burst=paired_run and (not burst or bool(models)),
            wide_pack=not wide_pack or bool(models),
            shared_scores=not shared_scores or bool(models),
            split_rms=split_rms,
            history=history,
            **variants,
        )
        model.bind()
        pipe = model.session.pipelines[0]
        if model.linked:
            for graph in [
                pipe.linked,
                *pipe.prefixes.values(),
                model.chunk.linked if model.chunk else None,
            ]:
                if graph is not None:
                    graph.cache_checks = (
                        batched
                        or staged
                        or paired_conv
                        or (cache_checks and bool(models))
                    )
        executed = model.session.variants[0]
        if vp_history:
            if (
                sum(m.vp_cache is not None for m in pipe.modules)
                != 12 * variants["vp_attention"]
            ):
                raise ValueError("Unexpected VP attention count")
            count = sum(m.vp_history for m in pipe.modules)
            if count != (18 if variants["vp_history"] else 0):
                raise ValueError(
                    "Expected exactly 18 vector history kernels in candidate"
                )
        if (
            residual_sums
            and models
            and len(executed.steps) != len(models[0].session.variants[0].steps) - 47
        ):
            raise ValueError("Expected 47 residual projections followed by split RMS")
        if (
            grouped_packs
            and models
            and len(executed.steps) != len(models[0].session.variants[0].steps) - 72
        ):
            raise ValueError("Expected 24 groups of four MLP packing steps")
        if packed_mlp and models and len(executed.steps) != specs[0]["steps"] - 24:
            raise ValueError("Expected 24 packed MLP activations")
        if packed_gate and models and len(executed.steps) != specs[0]["steps"] - 66:
            raise ValueError("Expected 18 projected and six sigmoid gates")
        if projected_conv and models and len(executed.steps) != specs[0]["steps"] - 18:
            raise ValueError("Expected 18 convolutions consuming QKV projections")
        if packed_norm and models and len(executed.steps) != specs[0]["steps"] - 48:
            raise ValueError(
                f"Expected 48 packed norms, got {specs[0]['steps'] - len(executed.steps)}"
            )
        if stream_projections and bool(pipe.linked.streams) != bool(models):
            raise ValueError("Expected shared-input projections only in candidate")
        if (
            stream_mlp
            and models
            and sum(pipe.linked.streams.values())
            != sum(specs[0]["streamed_products"]) + 96
        ):
            raise ValueError("Expected 24 additional MLP projection groups")
        if shared_scores and model.shared_scores != bool(models):
            raise ValueError("Expected a change in attention schedule")
        if (
            paired_run
            and not residual_sums
            and not packed
            and not staged
            and not shared_scores
            and not cache_checks
            and not reuse_code
            and not dual
            and bool(models)
            and not any(
                a.data != b.data
                for a, b in zip(
                    models[0].session.variants[0].steps, executed.steps, strict=True
                )
            )
        ):
            raise ValueError("No scheduled kernels changed")
        if (
            staged
            and models
            and pipe.linked.launch.code.size
            == models[0].session.pipelines[0].linked.launch.code.size
        ):
            raise ValueError("Staged projection did not change linked code size")
        if dual and bool(model.session.pipelines[0].linked.pairs) != bool(models):
            raise ValueError("Expected paired tensor products only in candidate")
        prepared = bool(models) or not cold_baseline
        model.session.pipelines[0].prepared = prepared
        if model.chunk is not None:
            model.chunk.prepared = prepared
        models.append(model)
        groups = list(
            launch_groups(model.session.pipelines[0].modules, model.group_size)
        )
        specs.append(
            dict(
                name=path.name if path else "scheduled-in-memory",
                groups=1 if model.linked else len(groups),
                linked=model.linked,
                cache_checks=batched
                or staged
                or paired_conv
                or (cache_checks and len(models) > 1),
                paired=model.paired,
                wide=model.wide,
                pinned_operands=model.resident,
                linear_wide=model.linear_wide,
                history=model.history,
                core_pairs=model.session.pipelines[0].linked.pairs
                if model.linked
                else 0,
                **variants,
                streamed_products=list(pipe.linked.streams.values())
                if model.linked
                else [],
                link_prefill=model.link_prefill,
                strided=paired_run or (strided and bool(len(models) > 1)),
                burst=paired_run and (not burst or len(models) > 1),
                shared_scores=model.shared_scores,
                wide_pack=model.wide and (not wide_pack or len(models) > 1),
                split_rms=split_rms,
                prepared=prepared,
                steps=executed.plan["steps"],
                width=p.constants[TABLE].shape[1],
                constant_bytes=executed.plan["constant_bytes"],
                arena_bytes=executed.plan["arena_bytes"],
                resident=before - rt.free_bytes(device),
            )
        )
    if (
        specs[0]["width"] != specs[1]["width"]
        or models[0].capacity != models[1].capacity
    ):
        raise ValueError("Mismatched models")
    measure = sample
    keys = ("tokens", "logits", "state")
    if device_greedy:
        from functools import partial
        from .verify_greedy import sample as greedy_sample

        measure = partial(greedy_sample, greedy=True)
        keys = ("tokens", "state")
    # Rounding current Q and K changes the scores and persistent state.
    # Require identical token sequences across paths, exact repeats within each
    # path, and the existing full-vocabulary tolerances against CPU references.
    repeats = {}
    for model in models:
        if device_greedy:
            model.bind_greedy()
            if same_attention and sum(
                len(p.trimmed) for p in model.greedy.linked.parts
            ) != (
                24 if row_head or indexed or packed_inputs or model is models[1] else 0
            ):
                raise ValueError("Unexpected trimmed MLP quartet count")
            if packed_inputs and (model.decode_inputs is not None) != (
                model is models[1]
            ):
                raise ValueError("Expected one input upload in candidate only")
            if vp_attention and (model.greedy.tiled is not None) != (
                model is models[0]
            ):
                raise ValueError("Expected tiled scores in baseline only")
            if tiled_scores and (model.greedy.tiled is not None) != (
                model is models[1]
            ):
                raise ValueError("Expected tiled scores in candidate only")
        measure(model, PROMPTS[0], 2)
    pairs = []
    for r in range(rounds):
        for j, ids in enumerate(PROMPTS):
            first = (r + j) % 2
            values = [None, None]
            for i in (first, 1 - first):
                try:
                    values[i] = measure(models[i], ids, n)
                except TimeoutError as exc:
                    raise TimeoutError(
                        f"Round {r}, prompt {j}, variant {i}, position {models[i].position}"
                    ) from exc
            if vp_history:
                for variant, value in enumerate(values):
                    signature = [value[k] for k in keys]
                    previous = repeats.setdefault((variant, j), signature)
                    if signature != previous:
                        changed = [
                            k
                            for k, old in zip(keys, previous, strict=True)
                            if value[k] != old
                        ]
                        if "state" in changed:
                            old = previous[keys.index("state")]
                            changed.extend(
                                k for k, v in value["state"].items() if v != old.get(k)
                            )
                        raise ValueError(
                            f"Non-repeatable VP comparison at round {r}, prompt {j}, "
                            f"variant {variant}, changed {changed}"
                        )
            for key in (
                ("tokens",)
                if vp_history and not tiled_scores and not same_attention
                else keys
            ):
                if values[0][key] != values[1][key]:
                    detail = ""
                    if key == "state":
                        a, b = values[0][key], values[1][key]
                        changed = sorted(
                            k for k in a.keys() | b.keys() if a.get(k) != b.get(k)
                        )
                        detail = f", changed {changed}, original {a}, scheduled {b}"
                    raise ValueError(
                        f"Different {key} at round {r}, prompt {j}{detail}"
                    )
            pairs.append(dict(first=first, original=values[0], scheduled=values[1]))
    return dict(
        device=device,
        chunk=chunk,
        rounds=rounds,
        n=n,
        specs=specs,
        device_greedy=device_greedy,
        pairs=pairs,
        reference=[compare(models[1], ref) for ref in refs],
        **(
            {"baseline_reference": [compare(models[0], ref) for ref in refs]}
            if vp_history
            else {}
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument(
        "candidate",
        type=Path,
        nargs="?",
        help="Omit to schedule the same weights in memory",
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument(
        "--pairs-only",
        action="store_true",
        help="Compare linked decoder with and without paired memory accesses",
    )
    p.add_argument(
        "--layout",
        action="store_true",
        help="Run both packages with linked decode and paired loads",
    )
    p.add_argument(
        "--wide",
        action="store_true",
        help="Compare four-column projection reductions on two linked packages",
    )
    p.add_argument(
        "--pin",
        action="store_true",
        help="Compare register reuse in linked formatted products",
    )
    p.add_argument(
        "--linear-wide",
        action="store_true",
        help="Compare wide convolution and BF16 control projections",
    )
    p.add_argument(
        "--link-prefill",
        action="store_true",
        help="Compare grouped vs linked prefill on linked decoders",
    )
    p.add_argument("--history", action="store_true")
    p.add_argument(
        "--wide-pack",
        action="store_true",
        help="Compare scalar and four-column packers with strided TE products",
    )
    p.add_argument(
        "--shared-scores",
        action="store_true",
        help="Compare replicated and shared GQA scores",
    )
    p.add_argument(
        "--burst",
        action="store_true",
        help="Compare serial and batched B distribution waits",
    )
    p.add_argument(
        "--shared-dots",
        action="store_true",
        help="Compare paired and shared history dot products",
    )
    p.add_argument(
        "--history-columns",
        action="store_true",
        help="Compare two-row updates and eight-column accumulation",
    )
    p.add_argument(
        "--wide-swiglu",
        action="store_true",
        help="Compare scalar and four-column SwiGLU",
    )
    p.add_argument(
        "--wide-norm",
        action="store_true",
        help="Compare paired and four-column normalization",
    )
    p.add_argument(
        "--dual",
        action="store_true",
        help="Compare separate and simultaneous narrow products with TE controls",
    )
    p.add_argument(
        "--paired-conv",
        action="store_true",
        help="Compare paired convolution state and activation stores",
    )
    p.add_argument(
        "--cache-checks",
        action="store_true",
        help="Reuse validation while module bindings and streams remain unchanged",
    )
    p.add_argument(
        "--reuse-code",
        action="store_true",
        help="Share repeated TE code in linked graphs",
    )
    p.add_argument(
        "--fused-update",
        action="store_true",
        help="Compare separate and fused rank-one updates with TE controls",
    )
    p.add_argument("--split-rms", action="store_true")
    p.add_argument("--strided", action="store_true")
    p.add_argument("--linked", action="store_true")
    p.add_argument(
        "--staged",
        action="store_true",
        help="Compare staged projection weight transfers",
    )
    p.add_argument(
        "--wide-io",
        action="store_true",
        help="Compare wide embedding and attention transfers with batched history",
    )
    p.add_argument(
        "--wide-history",
        action="store_true",
        help="Compare wider history updates with shared decay coefficients",
    )
    p.add_argument(
        "--interleaved",
        action="store_true",
        help="Compare four-channel gated activations and convolution",
    )
    p.add_argument(
        "--grouped-attention",
        action="store_true",
        help="Compare query reuse and wider attention value accumulation",
    )
    p.add_argument(
        "--residual-sums",
        action="store_true",
        help="Fuse RMS partials into residual projection sums",
    )
    p.add_argument(
        "--grouped-packs",
        action="store_true",
        help="Group four MLP packing steps with one synchronization",
    )
    p.add_argument(
        "--stream-projections",
        action="store_true",
        help="Compare pipelined projections sharing an activation",
    )
    p.add_argument(
        "--stream-mlp",
        action="store_true",
        help="Compare streaming of mixed-width MLP projections",
    )
    p.add_argument("--tokens", type=int, default=6)
    p.add_argument(
        "--cold-baseline",
        action="store_true",
        help="Rebuild driver commands on every baseline submission",
    )
    p.add_argument("--refs", type=Path, nargs="+", default=[])
    p.add_argument("-o", type=Path, required=True)
    p.add_argument(
        "--packed-norm",
        action="store_true",
        help="Compare separate and fused RMS scaling and packing with FP16 history",
    )
    p.add_argument(
        "--device-greedy",
        action="store_true",
        help="Measure decoding with on-device selection and check token IDs and state only",
    )
    p.add_argument(
        "--vp-history",
        action="store_true",
        help="Compare scalar and experimental VP history with FP16 storage. Requires --history --split-rms --refs",
    )
    p.add_argument(
        "--row-head",
        action="store_true",
        help="Compare paired and W8A16 vocabulary shards",
    )
    p.add_argument(
        "--indexed",
        action="store_true",
        help="Compare linear and indexed dispatch on linked kernels with packed inputs",
    )
    p.add_argument(
        "--packed-inputs",
        action="store_true",
        help="Compare three uploads with one per greedy step after trimming MLP projections",
    )
    p.add_argument(
        "--trim-mlp",
        action="store_true",
        help="Compare padded and trimmed MLP streams with VP attention and VP updates on both sides",
    )
    p.add_argument(
        "--vp-attention",
        action="store_true",
        help="Compare grouped VP attention to tiled scores with VP updates on both sides",
    )
    p.add_argument(
        "--tiled-scores",
        action="store_true",
        help="Keep VP history on both sides and compare shared K reads only",
    )
    p.add_argument(
        "--packed-mlp",
        action="store_true",
        help="Compare MLP activation and packing with and without fusion",
    )
    p.add_argument(
        "--packed-gate",
        action="store_true",
        help="Compare attention gates with and without fused activation packing",
    )
    p.add_argument(
        "--projected-conv",
        action="store_true",
        help="Compare separate QKV reconstruction against direct convolution",
    )
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    row = run(
        [args.baseline, args.candidate],
        args.device,
        args.chunk,
        args.rounds,
        args.tokens,
        args.refs,
        cold_baseline=args.cold_baseline,
        linked=args.linked,
        pairs_only=args.pairs_only,
        layout=args.layout,
        wide=args.wide,
        pin=args.pin,
        linear_wide=args.linear_wide,
        link_prefill=args.link_prefill,
        strided=args.strided,
        history=args.history,
        wide_pack=args.wide_pack,
        shared_scores=args.shared_scores,
        burst=args.burst,
        shared_dots=args.shared_dots,
        history_columns=args.history_columns,
        wide_swiglu=args.wide_swiglu,
        wide_norm=args.wide_norm,
        dual=args.dual,
        fused_update=args.fused_update,
        reuse_code=args.reuse_code,
        cache_checks=args.cache_checks,
        paired_conv=args.paired_conv,
        staged=args.staged,
        wide_io=args.wide_io,
        wide_history=args.wide_history,
        interleaved=args.interleaved,
        grouped_attention=args.grouped_attention,
        residual_sums=args.residual_sums,
        grouped_packs=args.grouped_packs,
        stream_projections=args.stream_projections,
        stream_mlp=args.stream_mlp,
        packed_norm=args.packed_norm,
        projected_conv=args.projected_conv,
        packed_gate=args.packed_gate,
        packed_mlp=args.packed_mlp,
        vp_history=args.vp_history,
        tiled_scores=args.tiled_scores,
        vp_attention=args.vp_attention,
        trim_mlp=args.trim_mlp,
        packed_inputs=args.packed_inputs,
        indexed=args.indexed,
        row_head=args.row_head,
        device_greedy=args.device_greedy,
        split_rms=args.split_rms,
    )
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    row.update(free_before=before, free_after=after)
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
