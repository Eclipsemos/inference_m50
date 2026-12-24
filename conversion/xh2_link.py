"""Link independently generated, position-relative Qwen kernels at bind time."""

import struct

import numpy as np

from inference import xh2_runtime as rt
from inference.hmm import _Reader
from inference.hmm_execution import describe
from inference.xh2_te_codegen import Instruction, _emit, _jump
from inference.xh2_vector import _branch, IO_OFFSET
from .qwen35_kernels import Kernel, parallel, tensor

_EXIT = 0xFC000073
_PROLOGUE = (
    _emit(Instruction("csrrs", 5, 0, None, 0xCF3)),
    _emit(Instruction("srli", 5, 5, None, 24)),
    _emit(Instruction("ld", 6, 5, None, IO_OFFSET)),
)
_SINGLE = {
    "qwen35_select",
    "qwen35_embedding",
    "split_ab",
    "pointwise_sigmoid",
    "qwen35_decay",
}
_PARALLEL = {
    "xh2_row_w8",
    "xh2_row_w4",
    "xh2_row_w16",
    "qwen35_parallel_rms",
    "qwen35_sum",
    "qwen35_scale",
    "qwen35_te_pack",
    "m64_te_rows_2048",
    "qwen35_te_reduce_join",
    "qwen35_te_reduce",
    "qwen35_bf16_projection",
    "qwen35_controls",
    "qwen35_conv_silu",
    "qwen35_qkv_norm",
    "qwen35_delta_four",
    "qwen35_delta_pairs",
    "qwen35_history",
    "qwen35_vp_history",
    "qwen35_top",
    "qwen35_rms_pairs",
    "parallel_swiglu",
    "qwen35_te_swiglu",
    "qwen35_parallel_embedding",
    "parallel_gate_split",
    "parallel_rope",
    "qwen35_parallel_gqa",
    "qwen35_vp_scores",
    "qwen35_vp_values",
    "qwen35_gqa_scores",
    "qwen35_gqa_values",
    "parallel_sigmoid_mul",
    "qwen35_te_join",
}


def _section(data):
    layout = describe(_Reader(data, 0, len(data)), True)
    k = layout["kernel"]
    start = k["file_offset"] + k["section_offset"]
    return layout, np.frombuffer(data, "<u4", k["section_bytes"] // 4, start)


def _promote(w):
    # A single-core entry masks four hart bits. On two cores only hart zero
    # may run its body, and all 32 harts must reach the parallel epilogue.
    if tuple(w[:3]) != (0xCF2022F3, 0xF2F293, _branch(5, 0, 4 * (len(w) - 4))) or tuple(
        w[-2:]
    ) != (0xFD000073, _EXIT):
        raise ValueError("Unsupported single-core entry")
    c = Kernel([tensor("x", (1,))], [tensor("y", (1,))])
    c.words = [
        *w[3:6],
        w[0],
        _emit(Instruction("andi", 5, 5, None, 31)),
        _branch(5, 0, 4 * (len(w) - 7)),
        *w[6:-2],
    ]
    return _section(parallel(c, "linked_single"))[1]


_HART_IDS = np.array(
    [_emit(Instruction("addi", 6, 0, None, h)) for h in range(32)], dtype="<u4"
)


def _projection_entry(w):
    """Skip tensor pointers on the three non-issuing lanes of a staged product."""
    from inference.xh2_te_codegen import WORKSPACE_OFFSET

    loads = [_emit(Instruction("ld", r, 6, None, 8 * (r - 14))) for r in range(14, 17)]
    shifts = [_emit(Instruction("srli", r, r, None, 6)) for r in range(14, 17)]
    if w[3:11].tolist() != [
        *loads,
        _emit(Instruction("ld", 17, 5, None, WORKSPACE_OFFSET)),
        *shifts,
        _emit(Instruction("srli", 17, 17, None, 6)),
    ]:
        return
    # Staged local-row projections do not reference workspace. Reuse its
    # two slots for a lane test, leaving every PC-relative offset intact.
    w[3:13] = [
        w[11],  # hart ID
        _emit(Instruction("andi", 31, 5, None, 3)),
        _branch(31, 0, 28),
        *loads,
        *shifts,
        w[12],  # full five-bit dispatch index on every lane
    ]


def _indexed_dispatch(w, *, projection=False):
    """Replace the generated 32-way hart dispatch in place, keeping every body and pool at its original offset."""
    from inference.xh2_isa import decode
    from inference.xh2_te import _barrier
    from inference.xh2_te_codegen import _issue

    mask = _emit(Instruction("andi", 5, 5, None, 31))
    hart = _emit(Instruction("csrrs", 5, 0, None, 0xCF2))
    barrier = list(_issue(_barrier(), {}))
    for p in np.flatnonzero(w == mask).tolist():
        if not p or w[p - 1] != hart:
            continue
        i = p + 1
        # Scalar kernels may rendezvous first. TE kernels set up pool pages.
        if np.array_equal(w[i : i + len(barrier)], barrier):
            i += len(barrier)
        while i + 1 < len(w) and w[i] & 127 == 0x17:
            rd = int(w[i]) >> 7 & 31
            if rd in (0, 5, 6) or w[i + 1] & 0xFFFFF != (rd << 15 | rd << 7 | 19):
                break
            i += 2
        if i + 96 > len(w):
            continue
        entries = w[i : i + 96].reshape(32, 3)
        if not np.array_equal(entries[:, 0], _HART_IDS) or not np.all(
            entries[:, 1] == _branch(5, 6, 8)
        ):
            continue
        jumps = []
        for h, word in enumerate(entries[:, 2]):
            jump = decode(int(word))
            if jump.op != "jal" or jump.rd != 0 or jump.imm % 4:
                raise ValueError("Unexpected hart jump")
            dest = i + 3 * h + 2 + jump.imm // 4
            if not i + 96 <= dest < len(w):
                raise ValueError("Unexpected hart target")
            jumps.append(_jump(4 * (dest - i - 4 - h)))
        # Both generated paths release x5 and x6 at the selected entry.
        # x2 (shared return), x3 (stream table) and pool bases stay live.
        out = w.copy()
        out[i : i + 4] = (
            2 << 20 | 5 << 15 | 1 << 12 | 5 << 7 | 19,  # slli x5,x5,2
            6 << 7 | 0x17,  # auipc x6,0
            _emit(Instruction("add", 6, 6, 5)),
            12 << 20 | 6 << 15 | 0x67,  # jalr zero,12(x6)
        )
        out[i + 4 : i + 36] = jumps
        out[i + 36 : i + 96] = 0x13
        if projection and p == 12:
            _projection_entry(out)
        return out
    return w


def _relocate(data, more, *, indexed=False):
    layout, w = _section(data)
    kind = layout["name"], layout["core_num"]
    if kind[0] in _SINGLE and kind[1] == 1:
        w = _promote(w)
    elif kind[0] not in _PARALLEL or kind[1] != 2:
        raise ValueError(f"Unsupported linked kernel {kind}")
    if layout["weight_count"]:
        raise ValueError("Unexpected embedded weights")
    return _terminate(_indexed_dispatch(w) if indexed else w, more)


def _terminate(w, more):
    exits = np.flatnonzero(w == _EXIT)
    if (
        tuple(w[:3]) != _PROLOGUE
        or len(exits) != 32
        or np.any(w[exits - 1] != 0xFD000073)
    ):
        raise ValueError("Unexpected Qwen entry or termination")
    # Only the entry grows. AUIPC references into each kernel's own constant
    # pool stay valid, including when the previous body ends on a half word.
    if more:
        w = w.copy()
        target = (w.nbytes + 7) & ~7
        for i in exits.tolist():
            w[i] = _jump(target - 4 * i)
    return w.tobytes()


def _independent(left, right):
    """Allow shared inputs, never overlapping outputs or a cross-kernel dependency."""

    def bounds(mod):
        def span(t):
            begin = t.buffer().ipu
            return begin, begin + t.info.size

        return [span(mod.get_dev_input(key)) for key in mod.inputs] + [
            span(mod.get_dev_output("y"))
        ]

    def separate(output, others):
        start, end = output
        return all(end <= other or stop <= start for other, stop in others)

    a, b = bounds(left), bounds(right)
    return separate(a[-1], b) and separate(b[-1], a[:-1])


def _split_code(
    data,
    *,
    split=True,
    staged=False,
    projections=1,
    trim_mlp=False,
    compact_mlp=False,
    alternate_reads=False,
    skip_top=False,
    worker=(),
    relative_worker=False,
    stream_pairs=False,
):
    from .qwen35_layout import product
    from .graph import _layout
    from inference.xh2_te_codegen import assemble

    outputs = _layout(data)[1]
    if len(outputs) != 1 or outputs[0][0] != "y":
        return None
    shape = outputs[0][1].shape
    widths = (512, 1024) if split else (32, 512, 1024, 1536, 2048)
    if (
        len(shape) != 3
        or shape[0] != 1
        or shape[1] not in (4, 16)
        or shape[2] not in widths
    ):
        return None
    _, rows, n = shape
    if data != product(n, rows // 4, resident=True, strided=True, burst=True):
        return None
    # Split variants require the linker's per-core IO table selection.
    image = assemble(
        2048,
        rows=rows,
        local_rows=True,
        prepacked=True,
        trim_rows=True,
        direct_cols=n,
        formatted=True,
        resident=True,
        strided=True,
        burst=True,
        split_cores=split,
        staged=staged,
        projections=projections,
        trim_mlp=trim_mlp,
        compact_mlp=compact_mlp,
        alternate_reads=alternate_reads,
        skip_top=skip_top,
        worker=worker,
        relative_worker=relative_worker,
        stream_pairs=stream_pairs,
    )[0]
    return np.frombuffer(image, "<u4")


def find_pairs(blobs, modules, *, staged=False):
    candidates = {}
    pairs = {}
    for i in range(len(blobs) - 1):
        data = blobs[i]
        if i - 1 in pairs or data != blobs[i + 1] or not modules[i].generated_te:
            continue
        if data not in candidates:
            candidates[data] = _split_code(data, staged=staged)
        if candidates[data] is not None and _independent(modules[i], modules[i + 1]):
            pairs[i] = candidates[data]
    return pairs


def _pair_streams(blobs, modules, pairs):
    """Only combine disjoint pairs. The second pair reads B before the first stores Y."""
    from .qwen35_layout import product

    target = product(1024, resident=True, strided=True, burst=True)
    starts = set()
    for i in sorted(pairs):
        if i - 2 in starts or i + 2 not in pairs:
            continue
        if blobs[i] == blobs[i + 2] == target and all(
            _independent(modules[j], modules[k])
            for j in (i, i + 1)
            for k in (i + 2, i + 3)
        ):
            starts.add(i)
    return starts


def _stream_layouts(blobs, modules, *, quartets=None, doublets=None, chunk=1):
    """Normalize the mixed widths of four original or two paired MLP projections."""
    from .qwen35_layout import product
    from .graph import _layout

    full, tail = (
        product(n, chunk, resident=True, strided=True, burst=True) for n in (2048, 1536)
    )
    (a, b), (y,) = _layout(full)
    (other_a, other_b), (other_y,) = _layout(tail)
    if (
        (a, b) != (other_a, other_b)
        or y[1].shape != (1, 4 * chunk, 2048)
        or other_y[1].shape != (1, 4 * chunk, 1536)
        or y[1].stride != other_y[1].stride
        or y[1].size != other_y[1].size
        or y[1].dtype != other_y[1].dtype
    ):
        raise ValueError("MLP projections must have identical physical extents")
    out = list(blobs)
    for i in range(len(blobs) - 3):
        if blobs[i] != full or tuple(blobs[i : i + 4]) != (full, tail, full, tail):
            continue
        quartet = modules[i : i + 4]
        if len({m.get_dev_input("a").buffer().ipu for m in quartet}) != 1:
            continue
        if any(
            not _independent(m, n)
            for j, m in enumerate(quartet)
            for n in quartet[j + 1 :]
        ):
            continue
        # Both weights are stored in two complete slabs and Y already
        # occupies full physical rows of 2048 FP16 elements. Consumers
        # retain the original logical widths and never read padding.
        out[i + 1] = out[i + 3] = full
        if quartets is not None:
            quartets.add(i)
    # Only group an isolated pair. Never change the interpretation of a
    # partial quartet, or introduce a trimmed tail inside a longer stream.
    for i in range(len(blobs) - 1):
        if (
            blobs[i] != full
            or blobs[i + 1] != tail
            or (i and blobs[i - 1] in (full, tail))
            or (i + 2 < len(blobs) and blobs[i + 2] in (full, tail))
        ):
            continue
        left, right = modules[i : i + 2]
        if left.get_dev_input("a").buffer().ipu == right.get_dev_input(
            "a"
        ).buffer().ipu and _independent(left, right):
            out[i + 1] = full
            if doublets is not None:
                doublets.add(i)
    return out


def find_streams(blobs, modules, *, chunk=1):
    """Group consecutive full-width projections with one shared activation."""
    from .qwen35_layout import product

    target = product(2048, chunk, resident=True, strided=True, burst=True)
    streams = {}
    i = 0
    while i < len(blobs):
        if blobs[i] != target:
            i += 1
            continue
        source = modules[i].get_dev_input("a").buffer().ipu
        count = 1
        while count < 8 and i + count < len(blobs) and blobs[i + count] == target:
            mod = modules[i + count]
            if mod.get_dev_input("a").buffer().ipu != source or not all(
                _independent(prev, mod) for prev in modules[i : i + count]
            ):
                break
            count += 1
        size = 1 << (count.bit_length() - 1)
        if size > 1:
            streams[i] = size
        i += size
    return streams


def _call(distance):
    """AUIPC/JALR with a private link register, beyond JAL's 1 MiB range."""
    if distance % 4 or not 0 < distance < 1 << 30:
        raise ValueError("Invalid shared code distance")
    hi = (distance + 2048) & ~4095
    return struct.pack(
        "<II",
        hi | 2 << 7 | 0x17,
        ((distance - hi) & 4095) << 20 | 2 << 15 | 2 << 7 | 0x67,
    )


def _routine(body):
    # The generated straight-line TE kernels leave x2 unused. Start after
    # the shared prologue. Preserve the original constant pool alignment.
    words = np.frombuffer(body, "<u4").copy()
    words[words == _EXIT] = 2 << 15 | 0x67
    return words[3:].tobytes() + bytes(-len(body) % 8)


def _io_offset(index, stagger):
    # Two groups of 64 pointers. Keep the low ten address bits of each
    # group's first lookup in 512..1023, away from page-aligned descriptors.
    return 8 * index + (512 * (1 + index // 64) if stagger else 0)


def _staggered_table(tables, cycles=None):
    """Lay out a short segment without splitting any relative lookup."""
    if not 1 <= len(tables) <= 128:
        raise ValueError("Expected 1..128 IO bindings")
    entries = np.zeros(256, dtype="<u8")
    if cycles is not None:
        entries[0] = cycles.ipu
    addresses = [t.ipu for t in tables]
    # A regular stream starting below 64 can look ahead seven entries.
    # A merged vocabulary stream can reach eight, but must end by entry 70.
    # A worker starting at 64 reads entry 63 using a negative displacement.
    # Copy both sides of the boundary, retaining the original entry order.
    entries[64 : 64 + min(71, len(tables))] = addresses[:71]
    if len(tables) > 64:
        entries[128 + 63 : 128 + len(tables)] = addresses[63:]
    return entries


def _cycle_stamp(count, index, *, stagger=False):
    """Hart zero writes one 64-bit cycle count into a private IO table slot."""
    if not 0 <= index < count <= 255:
        raise ValueError("Cycle tracing needs 1..255 bindings per segment")
    offset = index * 8
    return struct.pack(
        "<6I",
        _emit(Instruction("csrrs", 28, 0, None, 0xCF2)),
        _emit(Instruction("andi", 28, 28, None, 31)),
        _branch(28, 0, 16),
        _emit(Instruction("csrrs", 30, 0, None, 0xC00)),
        _emit(Instruction("ld", 29, 6, None, 0 if stagger else count * 8)),
        (offset >> 5) << 25 | 30 << 20 | 29 << 15 | 3 << 12 | (offset & 31) << 7 | 0x23,
    )


def _combine_vocab(streams, workers, starts, skip, stagger):
    """Return workers and stream widths without changing the IO table."""
    from .qwen35_overlap import paired_offsets

    widths = dict(streams)
    jobs = dict(workers)
    for i in starts:
        if any(streams.get(k) != 4 or k not in jobs for k in (i, i + 5, i + 10)):
            raise ValueError("Expected three complete vocabulary streams")
        # The first four products and the next four are separated by top.
        # The staggered table has copies up to entry 70 on the lower page.
        if stagger and i < 64 and i + 8 > 70:
            raise ValueError("Missing staggered vocabulary descriptor")
        first = jobs.pop(i + 5)
        second = jobs[i + 10]
        if first not in paired_offsets() or second not in paired_offsets():
            raise ValueError("Expected paired selection workers")
        offset = _io_offset(i + 4, stagger) - _io_offset(i + 10, stagger)
        jobs[i + 10] = (
            _emit(Instruction("ld", 6, 3, None, offset)),
            *first[1:],
            *second,
        )
        skip.add(i + 5)
        widths[i] = 8
    return jobs, widths


def link(
    blobs,
    *,
    pairs=None,
    pair_streams=(),
    reuse=False,
    staged=False,
    streams=None,
    trimmed=(),
    compact_mlp=False,
    alternate_reads=False,
    indexed=False,
    workers=None,
    vocab_pairs=(),
    early_dot=False,
    history_candidates=(),
    share_selection=False,
    trace_cycles=False,
    stagger=False,
):
    """Insert one extra table lookup after each IO load. Preserve 8-byte alignment."""
    if not 1 <= len(blobs) <= 4096:
        raise ValueError("Invalid linked sequence length")
    if stagger and len(blobs) > 128:
        raise ValueError("Expected at most 128 staggered IO bindings")
    pairs = pairs or {}
    streams = streams or {}
    if any(streams.get(i) not in (2, 4) for i in trimmed):
        raise ValueError("Expected a complete two- or four-projection MLP stream")
    skip = set()
    if pair_streams:
        from .qwen35_layout import product

        target = product(1024, resident=True, strided=True, burst=True)
        for i in sorted(pair_streams):
            if (
                not staged
                or type(i) is not int
                or i < 0
                or i + 4 > len(blobs)
                or i in skip
                or i not in pairs
                or i + 2 not in pairs
                or any(blobs[j] != target for j in range(i, i + 4))
            ):
                raise ValueError("Invalid sequence of split projection pairs")
            skip.add(i + 2)
    if streams:
        from .qwen35_layout import product

        targets = {
            product(2048, k, resident=True, strided=True, burst=True) for k in (1, 4)
        }
        for i, n in sorted(streams.items()):
            if (
                not staged
                or type(n) is not int
                or n not in (2, 4, 8)
                or type(i) is not int
                or i < 0
                or i + n > len(blobs)
                or blobs[i] not in targets
                or i in skip
                or any(
                    blobs[j] != blobs[i] or j in pairs or j - 1 in pairs
                    for j in range(i, i + n)
                )
            ):
                raise ValueError("Invalid staged projection group")
            skip.update(range(i + 1, i + n))
    workers = workers or {}
    offsets = {}
    if share_selection and reuse and workers:
        from .qwen35_overlap import paired_offsets, relative_worker

        offsets = paired_offsets()
    for i in workers:
        if (
            i <= 0
            or streams.get(i) not in (4, 8)
            or i in trimmed
            or i - 1 in skip
            or i - 1 in pairs
            or i - 2 in pairs
        ):
            raise ValueError("Expected independent worker preceding a full stream")
        skip.add(i - 1)
    dots = set()
    if staged and early_dot:
        from .qwen35_overlap import schedule_dots, dot_worker

        blobs, dots = schedule_dots(blobs)
    histories = set()
    if dots and history_candidates:
        from .qwen35_overlap import conv_worker, schedule_history

        blobs, histories = schedule_history(
            blobs, streams, history_candidates, dots, workers, trimmed
        )
    widths = {**streams, **dict.fromkeys(pair_streams, 4)}
    if vocab_pairs:
        workers, widths = _combine_vocab(widths, workers, vocab_pairs, skip, stagger)
    parts = []
    cache = {}
    routines = {}
    calls = []
    pos = 0
    if reuse:
        from .qwen35_layout import product
        from .xh2_row import product as row_product
        from collections import Counter

        # Restrict sharing to the exact code generators with a free x2.
        allowed = {
            product(n, chunk, resident=True, strided=True, burst=True)
            for n in (512, 1024, 1536, 2048)
            for chunk in (1, 4)
        }
        from .qwen35_combined import split_product

        allowed.add(split_product())
        allowed.add(row_product(16384))
        allowed.add(row_product(16384, bits=4))
        counts = Counter(
            (data, i in pairs, widths.get(i, 1), i in trimmed)
            for i, data in enumerate(blobs)
            if i not in skip
            and i - 1 not in pairs
            and i + widths.get(i, 2 if i in pairs else 1) < len(blobs)
        )
    for i, data in enumerate(blobs):
        if i - 1 in pairs or i in skip:
            continue
        count = widths.get(i, 1)
        dual = i in pairs
        more = i + widths.get(i, 2 if dual else 1) < len(blobs)
        trim = i in trimmed
        worker = dot_worker() if i in dots else workers.get(i, ())
        if i in histories:
            worker = conv_worker()
        start = offsets.get(worker) if more else None
        if start is not None:
            worker = relative_worker()
        shared = (
            reuse
            and more
            and data in allowed
            and counts[data, dual, count, trim] > 1
            and (i not in workers or start is not None)
        )
        key = (
            data,
            more and not shared,
            dual,
            count,
            trim,
            worker,
            start is not None,
            i in vocab_pairs,
        )
        if key not in cache:
            image = pairs.get(i)
            if i in pair_streams:
                image = _split_code(data, staged=True, stream_pairs=True)
            elif staged and not dual:
                image = _split_code(
                    data,
                    split=False,
                    staged=True,
                    projections=count,
                    trim_mlp=trim,
                    compact_mlp=compact_mlp and trim and count == 4,
                    alternate_reads=alternate_reads and count > 1,
                    skip_top=i in vocab_pairs,
                    worker=worker,
                    relative_worker=start is not None,
                )
            if image is None:
                cache[key] = _relocate(data, key[1], indexed=indexed)
            else:
                if indexed:
                    image = _indexed_dispatch(image, projection=staged and not worker)
                cache[key] = _terminate(image, key[1])
        body = cache[key]
        select = b""
        if dual:
            # x5 must retain the descriptor base until the workspace load.
            select = struct.pack(
                "<4I",
                _emit(Instruction("csrrs", 31, 0, None, 0xCF2)),
                _emit(Instruction("andi", 31, 31, None, 16)),
                _emit(Instruction("srli", 31, 31, None, 1)),
                _emit(Instruction("add", 6, 6, 31)),
            )
        offset = _io_offset(i, stagger)
        hi = (offset + 2048) & ~4095
        # x3 keeps the address of this group's first table entry.
        access = (
            (
                _emit(Instruction("addi", 3, 6, None, offset - hi)),
                _emit(Instruction("ld", 6, 3, None, 0)),
            )
            if count > 1 or worker
            else (_emit(Instruction("ld", 6, 6, None, offset - hi)), 0x13)
        )
        header = (
            body[:12]
            + (_cycle_stamp(len(blobs), i, stagger=stagger) if trace_cycles else b"")
            + select
            + struct.pack(
                "<4I",
                _emit(Instruction("lui", 31, imm=hi)),
                _emit(Instruction("add", 6, 6, 31)),
                *access,
            )
        )
        if start is not None:
            # Shards begin at multiples of 16384. Keep the call aligned.
            header += struct.pack("<II", _emit(Instruction("lui", 4, imm=start)), 0x13)
        parts.append(header)
        pos += len(header)
        if shared:
            if key not in routines:
                routines[key] = _routine(body)
            calls.append((len(parts), pos, key))
            parts.append(b"")
            pos += 12
        else:
            parts.append(body[12:] + bytes(-len(body) % 8))
            pos += len(parts[-1])
    addresses = {}
    for key, code in routines.items():
        addresses[key] = pos + 4
        parts.append(bytes(4) + code)
        pos += 4 + len(code)
    for index, pc, key in calls:
        parts[index] = _call(addresses[key] - pc) + struct.pack("<I", 0x13)
    return b"".join(parts)


def _local_values(blobs, modules):
    """Forward private V and optionally K only in a complete packed greedy group, within one launch."""
    from .qwen35_greedy import _vp_history
    from .qwen35_conv import normalized_conv
    from .qwen35_controls import controls
    from .qwen35_layout import product

    out = list(blobs)
    matches = []
    conv = {
        normalized_conv(ring=True, paired=p, packed_qk=True): p for p in (False, True)
    }
    folded = normalized_conv(ring=True, packed_qk=True, folded=True)
    conv[folded] = False
    for i in range(len(blobs) - 3):
        if (
            blobs[i] not in conv
            or blobs[i + 1] != product(32, resident=True, strided=True, burst=True)
            or blobs[i + 2] != controls(folded=blobs[i] == folded)
            or blobs[i + 3] != _vp_history(True)
        ):
            continue
        # pack_queries already checked the unique consumer. These two
        # intervening kernels use neither a stack frame nor private scratch.
        producer, consumer = modules[i], modules[i + 3]
        if any(
            producer.get_dev_output(k).buffer().ipu
            != consumer.get_dev_input(k).buffer().ipu
            for k in ("q", "k", "v")
        ):
            continue
        out[i] = normalized_conv(
            ring=True,
            paired=conv[blobs[i]],
            packed_qk=True,
            local_v=True,
            local_k=blobs[i] == folded,
            folded=blobs[i] == folded,
        )
        out[i + 3] = _vp_history(True, local_v=True, local_k=blobs[i] == folded)
        matches.append(i)
    return out, matches


def _local_gates(blobs, modules):
    """Keep a private copy of each half head until the adjacent gate."""
    from .qwen35_greedy import _vp_history
    from .qwen35_gate import normalized_gate

    out = list(blobs)
    matches = []
    histories = {_vp_history(True, local_v=True, local_k=k): k for k in (False, True)}
    gates = {
        normalized_gate(**opts): normalized_gate(**opts, local_gate=True)
        for opts in ({}, dict(two_rows=True), dict(two_rows=True, scaled_rows=True))
    }
    opts = dict(two_rows=True, scaled_rows=True, folded=True)
    gates[normalized_gate(**opts)] = normalized_gate(**opts, local_gate=True)
    for i in range(len(blobs) - 1):
        if blobs[i] not in histories or blobs[i + 1] not in gates:
            continue
        if (
            modules[i].get_dev_output("y").buffer().ipu
            != modules[i + 1].get_dev_input("x").buffer().ipu
        ):
            continue
        out[i] = _vp_history(
            True, local_v=True, local_gate=True, local_k=histories[blobs[i]]
        )
        out[i + 1] = gates[blobs[i + 1]]
        matches.append(i)
    return out, matches


def _local_residuals(blobs, modules):
    """Forward each hart's 32 residuals only within the same launch."""
    from .qwen35_rms import scale_pack
    from .qwen35_wide import tile

    out = list(blobs)
    matches = []
    # Both the ordinary and paired layouts produce the same FP32 stripe.
    rows = {}
    for n, combine, split in (
        (2, False, False),
        (4, False, False),
        (1, True, False),
        (1, True, True),
        (2, True, False),
    ):
        opts = dict(residual=True, sums=True, combine=combine, split_columns=split)
        rows[tile(1024, n, **opts)] = tile(1024, n, **opts, keep_stripe=True)
    for n in (2, 4):
        opts = dict(residual=True, sums=True, two_rows=True)
        rows[tile(1024, n, **opts)] = tile(1024, n, **opts, keep_stripe=True)
    scales = {
        scale_pack(**opts): scale_pack(**opts, local_stripe=True)
        for opts in ({}, dict(two_rows=True), dict(two_rows=True, scaled_rows=True))
    }
    for i in range(len(blobs) - 1):
        replacement = rows.get(blobs[i])
        if replacement is None or blobs[i + 1] not in scales:
            continue
        a, b = modules[i : i + 2]
        if any(
            a.get_dev_output(src).buffer().ipu != b.get_dev_input(dst).buffer().ipu
            for src, dst in (("out", "x"), ("sums", "sums"))
        ):
            continue
        out[i] = replacement
        out[i + 1] = scales[blobs[i + 1]]
        matches.append(i)
    return out, matches


class Linked:
    """Synchronous launch for a fixed graph. Reject stale addresses before execution."""

    def __init__(
        self,
        blobs,
        modules,
        *,
        dual=False,
        reuse=False,
        staged=False,
        stream_projections=False,
        stream_pairs=True,
        local_residuals=True,
        local_values=True,
        overlap_history=True,
        local_gates=True,
        stream_mlp=False,
        trim_mlp=False,
        compact_mlp=False,
        alternate_reads=False,
        merge_vocab=False,
        share_selection=False,
        indexed=False,
        timeout_us=8_000_000,
        stream_chunk=1,
        trace_cycles=False,
        stagger=False,
    ):
        if not modules or len(blobs) != len(modules):
            raise ValueError("Mismatched linked modules")
        first = modules[0]
        self.device = first.device
        self.manager = first.manager
        self.workspace = first.manager.workspace
        self.cache_checks = True
        self._checked = None
        self.bindings = []
        for mod in modules:
            if mod.manager is not first.manager or mod.weight_count:
                raise ValueError("Expected shared device and workspace")
            mod.sync()
            mod._prepare()
            self.bindings.append((mod, mod.io))
        self.local_values = []
        if staged and stream_projections and local_values:
            blobs, self.local_values = _local_values(blobs, modules)
        self.local_gates = []
        if self.local_values and local_gates:
            blobs, self.local_gates = _local_gates(blobs, modules)
        self.local_residuals = []
        if staged and stream_projections and local_residuals:
            blobs, self.local_residuals = _local_residuals(blobs, modules)
        pairs = find_pairs(blobs, modules, staged=staged) if dual else {}
        self.pairs = len(pairs)
        self.pair_streams = (
            _pair_streams(blobs, modules, pairs)
            if pairs and staged and stream_projections and stream_pairs
            else set()
        )
        if stream_chunk not in (1, 4):
            raise ValueError("Expected one or four positions per projection stream")
        quartets = set()
        doublets = set()
        if staged and stream_projections and stream_mlp:
            blobs = _stream_layouts(
                blobs, modules, quartets=quartets, doublets=doublets, chunk=stream_chunk
            )
        self.streams = (
            find_streams(blobs, modules, chunk=stream_chunk)
            if staged and stream_projections
            else {}
        )
        self.trimmed = {i for i in quartets if trim_mlp and self.streams.get(i) == 4}
        self.trimmed.update(
            i for i in doublets if trim_mlp and self.streams.get(i) == 2
        )
        from .qwen35_overlap import history_streams, schedule

        workers = schedule(blobs, modules, self.streams)
        self.overlapped = len(workers)
        self.vocab_pairs = ()
        if merge_vocab and workers and not share_selection:
            from .qwen35_overlap import vocabulary_pairs

            self.vocab_pairs = vocabulary_pairs(blobs, modules, self.streams, workers)
        code = rt._upload(
            self.device,
            link(
                blobs,
                workers=workers,
                vocab_pairs=self.vocab_pairs,
                early_dot=bool(self.local_values),
                history_candidates=history_streams(
                    modules, self.streams, self.local_values, self.workspace.size
                )
                if overlap_history and self.local_values and stream_chunk == 1
                else (),
                share_selection=share_selection,
                pairs=pairs,
                pair_streams=self.pair_streams,
                reuse=reuse,
                staged=staged,
                streams=self.streams,
                trimmed=self.trimmed,
                compact_mlp=compact_mlp,
                alternate_reads=alternate_reads,
                indexed=indexed,
                stagger=stagger,
                trace_cycles=trace_cycles,
            ),
        )
        tables = [io for mod, io in self.bindings]
        self.cycles = None
        if trace_cycles:
            self.cycles = self.device.allocate(8 * len(tables))
            self.cycles.zero()
        if stagger:
            self.io = rt._upload(self.device, _staggered_table(tables, self.cycles))
        else:
            if self.cycles is not None:
                tables.append(self.cycles)
            self.io = rt._table(self.device, tables)
        packet = rt.parameters(
            first.sched.ipu,
            self.workspace.ipu if self.workspace else 0,
            self.io.ipu,
            len(modules),
            0,
            0,
        )
        self.launch = rt.driver.Launch(code, packet, 2, timeout_us)

    def check(self):
        if self.manager.workspace is not self.workspace:
            raise ValueError("Linked Qwen workspace changed")
        epoch = rt._link_epoch
        if not self.cache_checks or self._checked is not epoch:
            # Capture the epoch before sync. Never cache a failed check or
            # assume that a third-party stream publishes its submissions.
            cacheable = self.cache_checks
            for mod, io in self.bindings:
                mod.sync()
                if mod.io is not io or mod.manager is not self.manager:
                    raise ValueError("Linked Qwen bindings changed")
                if type(mod) is not rt.Module or type(mod.stream) is not rt.Stream:
                    cacheable = False
            self._checked = epoch if cacheable else None

    def run(self):
        self.check()
        self.device.submit_prepared([self.launch])


def _segments(count, pairs, width=240):
    """Keep both halves of a split projection in one linked kernel."""
    start = 0
    while start < count:
        end = min(count, start + width)
        if end - 1 in pairs:
            end += 1
        yield slice(start, end)
        start = end


def _stream_segments(count, pairs, streams):
    """Finish the current pair or stream before the next launch."""
    start = 0
    end = 0
    while end < count:
        end += streams.get(end, 2 if end in pairs else 1)
        if end - start >= 120 or end == count:
            yield slice(start, end)
            start = end


def _keep_buffered_pairs(segments, buffered):
    """Move the first pair to the next launch if a cut splits a double buffer."""
    for i, following in enumerate(segments[1:]):
        current = segments[i]
        start = current.stop - 2
        if start in buffered and following.stop - start <= 128:
            # Keep all later cuts fixed and stay within the staggered IO table.
            segments[i] = slice(current.start, start)
            segments[i + 1] = slice(start, following.stop)


class Segmented:
    """One ordered driver group of shorter kernels for batched greedy decode."""

    def __init__(
        self,
        blobs,
        modules,
        *,
        dual=False,
        reuse=False,
        staged=False,
        stream_projections=False,
        stream_pairs=True,
        local_residuals=True,
        local_values=True,
        overlap_history=True,
        local_gates=True,
        stream_mlp=False,
        trim_mlp=False,
        compact_mlp=False,
        alternate_reads=False,
        merge_vocab=False,
        share_selection=False,
        indexed=False,
        trace_cycles=False,
        stagger=True,
    ):
        if not 1 <= len(blobs) <= 4096 or len(blobs) != len(modules):
            raise ValueError("Expected a complete linked sequence")
        if any(m.manager is not modules[0].manager for m in modules):
            raise ValueError("Expected shared device and workspace")
        pairs = find_pairs(blobs, modules, staged=staged) if dual else {}
        if staged and stream_projections:
            # Shorten long device-greedy launches without breaking a stream
            # of products sharing one activation. The whole group still
            # executes synchronously with the same total timeout budget.
            layouts = _stream_layouts(blobs, modules) if stream_mlp else blobs
            streams = find_streams(layouts, modules)
            segments = list(_stream_segments(len(blobs), pairs, streams))
            if pairs and stream_pairs and len(segments) > 1:
                _keep_buffered_pairs(segments, _pair_streams(blobs, modules, pairs))
        else:
            segments = list(_segments(len(blobs), pairs))
        self.parts = [
            Linked(
                blobs[s],
                modules[s],
                dual=dual,
                reuse=reuse,
                staged=staged,
                stream_projections=stream_projections,
                stream_pairs=stream_pairs,
                local_residuals=local_residuals,
                local_values=local_values,
                overlap_history=overlap_history,
                local_gates=local_gates,
                stream_mlp=stream_mlp,
                trim_mlp=trim_mlp,
                compact_mlp=compact_mlp,
                alternate_reads=alternate_reads,
                merge_vocab=merge_vocab,
                share_selection=share_selection,
                indexed=indexed,
                timeout_us=8_000_000 // len(segments),
                stagger=stagger and staged and stream_projections,
                trace_cycles=trace_cycles,
            )
            for s in segments
        ]
        self.pairs = sum(p.pairs for p in self.parts)
        if self.pairs != len(pairs):
            raise ValueError("Changed paired projections")
        self.launches = [p.launch for p in self.parts]

    def run(self):
        for part in self.parts:
            part.check()
        self.parts[0].device.submit_prepared(self.launches)
