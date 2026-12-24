"""Overlap vocabulary selection and current Q.K dots with independent projections."""

from functools import lru_cache
from inference.xh2_te_codegen import _emit, Instruction
from .qwen35_greedy import top, SIZES, _top_kernel


@lru_cache(None)
def workers(start, paired, *, relative=False):
    # The linked IO table in x3 points to the next projection. The previous
    # descriptor is the top operation. x4 selects the logical stripe.
    words = _top_kernel(SIZES, start, paired, worker=True, relative=relative).words
    body = [_emit(Instruction("ld", 6, 3, None, -8))]
    for w in words[3:]:
        if w == _emit(Instruction("csrrs", 28, 0, None, 0xCF2)):
            w = _emit(Instruction("addi", 28, 4, None, 0))
        body.append(w)
    return tuple(body)


@lru_cache(None)
def relative_worker():
    """Select a local ID, then add the shard base from x17 at the final store."""
    return workers(0, True, relative=True)


@lru_cache(None)
def paired_offsets():
    """Only recognize complete aligned paired shards, with no EOS exclusion."""
    return {workers(start, True): start for start in range(0, 245760, sum(SIZES))}


def schedule(blobs, modules, streams):
    def spans(mod):
        for items, get in (
            (mod.inputs, mod.get_dev_input),
            (mod.outputs, mod.get_dev_output),
        ):
            for name in items:
                t = get(name)
                base = t.buffer().ipu
                yield base, base + t.info.size

    result = {}
    for i, n in streams.items():
        if not i or n not in (4, 8):
            continue
        marker = getattr(modules[i - 1], "_previous_top", None)
        if marker is None:
            continue
        start, paired = marker
        if blobs[i - 1] != top(SIZES, start, paired=paired):
            raise ValueError("Unexpected vocabulary worker")
        previous = list(spans(modules[i - 1]))
        if any(
            a < d and c < b
            for m in modules[i : i + n]
            for a, b in spans(m)
            for c, d in previous
        ):
            continue
        result[i] = workers(start, paired)
    return result


def vocabulary_pairs(blobs, modules, streams, jobs):
    """Match 14 paired shards after the first shard with residual weights.

    Each merged stream crosses one top descriptor. Its two selections run
    during the following stream, extending both sets of score lifetimes.
    Require private score storage across the entire run, including the
    preceding top's inputs and all the per-shard result slots.
    """
    from .qwen35_layout import product

    starts = sorted(jobs)
    if len(starts) != 14 or starts != [starts[0] + 5 * i for i in range(14)]:
        return ()
    first = starts[0]
    if first < 1 or starts[-1] + 4 >= len(blobs):
        return ()
    full = product(2048, resident=True, strided=True, burst=True)
    source = (
        modules[first].get_dev_input("a").buffer().ipu if blobs[first] == full else None
    )
    if source is None:
        return ()

    def span(t):
        addr = t.buffer().ipu
        return addr, addr + t.info.size

    slots = []
    reads = []
    for j in range(15):
        index = first + j * 5 - 1
        op = modules[index]
        if blobs[index] != top(SIZES, j * sum(SIZES), paired=bool(j)) or getattr(
            op, "_previous_top", None
        ) != (j * sum(SIZES), bool(j)):
            return ()
        slots.append(span(op.get_dev_output("best")))
        if not j:
            reads.extend(span(op.get_dev_input(k)) for k in op.inputs)
            continue
        start = index - 4
        if streams.get(start) != 4 or len(op.inputs) != 4:
            return ()
        for k, name in enumerate(op.inputs):
            mod = modules[start + k]
            if (
                blobs[start + k] != full
                or mod.get_dev_input("a").buffer().ipu != source
            ):
                return ()
            reads.extend(span(mod.get_dev_input(arg)) for arg in ("a", "b"))
            score = span(mod.get_dev_output("y"))
            if score != span(op.get_dev_input(name)):
                return ()
            slots.append(score)
    slots.sort()
    if any(a[1] > b[0] for a, b in zip(slots, slots[1:])):
        return ()
    if any(a < d and c < b for a, b in slots for c, d in reads):
        return ()
    # Leave the first worker and the last four products at their original
    # widths. Each pair can then hand off both tops to a subsequent worker.
    pairs = tuple(starts[1:-1:2])
    # On staggered tables the first page has a copy through entry 70.
    if any(i < 64 and i + 8 > 70 for i in pairs):
        return ()
    return pairs


@lru_cache(None)
def dot_worker():
    """Read Q through the history binding two entries ahead. K is hart-local."""
    from .qwen35_history import _current_dot
    from .qwen35_te import STACK_TOP
    from .qwen35_vp import workspace, _shl, _skip
    from .xh2_scalar import Kernel
    from inference.xh2_te_codegen import WORKSPACE_OFFSET

    c = Kernel([], [])
    c.words.clear()
    # x3 addresses the projection in the linked table. Only odd harts
    # carry private K. The worker returns through x1.
    c.i("ld", 6, 3, 16)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    c.i("srli", 29, 28, 1)
    stride = workspace(256) // 16
    c.li(30, stride)
    c.r("mul", 30, 29, 30)
    c.i("csrrs", 5, 0, 0xCF3)
    c.i("srli", 5, 5, 24)
    c.i("ld", 18, 5, WORKSPACE_OFFSET)
    c.r("add", 18, 18, 30)
    c.i("andi", 27, 28, 1)
    skip = len(c.words)
    c.words.append(0)
    c.i("ld", 10, 6, 0)
    _shl(c, 7, 29, 9)
    c.r("add", 10, 10, 7)
    c.li(11, STACK_TOP - 512)
    _current_dot(c)
    c.li(7, stride - 8)
    c.r("add", 7, 18, 7)
    c.store(30, 7)
    _skip(c, skip, 27)
    return tuple(c.words)


def schedule_dots(blobs):
    """Only move the dot across a control pair between local K and its consumer."""
    from .qwen35_conv import normalized_conv
    from .qwen35_controls import controls
    from .qwen35_greedy import _vp_history
    from .qwen35_layout import product

    group = [
        normalized_conv(
            ring=True, packed_qk=True, local_v=True, local_k=True, folded=True
        ),
        product(32, resident=True, strided=True, burst=True),
        controls(folded=True),
    ]
    replacements = {
        _vp_history(True, local_v=True, local_k=True, local_gate=g): _vp_history(
            True, local_v=True, local_k=True, local_gate=g, dot_ready=True
        )
        for g in (False, True)
    }
    out = list(blobs)
    dots = set()
    for i in range(1, len(out) - 2):
        if out[i + 2] in replacements and out[i - 1 : i + 2] == group:
            dots.add(i)
            out[i + 2] = replacements[out[i + 2]]
    return out, dots


@lru_cache(None)
def conv_worker():
    """Compute three historical convolution terms on the idle projection lanes."""
    from .qwen35_conv import _shared_history, _HISTORY, _ring_pointers, _taps
    from .qwen35_kernels import Kernel, _sd
    from .qwen35_vp import _shl
    from .qwen35_wide import out4
    from inference.xh2_vector import _branch

    c = Kernel([], [])
    c.words.clear()
    # x3 points to projection 0. conv is four entries ahead.
    c.i("ld", 6, 3, 32)
    c.i("ld", 11, 6, 24)
    c.i("ld", 27, 6, 32)
    c.i("ld", 13, 6, 64)
    c.i("lw", 27, 27, 0)
    c.li(28, 0x55555556)
    c.r("mul", 28, 28, 27)
    c.i("srli", 28, 28, 32)
    c.li(6, 3)
    c.r("mul", 28, 28, 6)
    c.r("sub", 28, 27, 28)
    # x8 = hart and x9 = lane 0's stripe (64 channels)
    c.add(8, 1, 4)
    c.i("srli", 7, 4, 2)
    c.i("andi", 6, 4, 3)
    c.li(9, 3)
    c.r("mul", 9, 9, 7)
    c.r("add", 9, 9, 6)
    c.add(4, 0, 11)
    c.add(5, 0, 13)
    c.li(12, _HISTORY)
    # h owns Q (even) or K (odd) for head h//2 plus V stripe h.
    # Lane 0 runs the projection. Lanes 1 and 2 split its Q and lane 3
    # computes its V. Stripe numbers 0..31, 32..63 and 64..95 are Q, K, V.
    for stripe in range(4):
        if stripe < 2:
            c.i("andi", 6, 8, 1)
            _shl(c, 6, 6, 5)
            c.i("srli", 7, 8, 1)
            _shl(c, 7, 7, 1)
            c.r("add", 6, 6, 7)
            c.add(6, stripe)
        elif stripe == 2:
            c.add(6, 64, 8)
        else:
            c.i("srli", 7, 8, 2)
            _shl(c, 7, 7, 2)
            c.i("andi", 6, 8, 3)
            c.add(6, -1)
            c.li(11, 2)
            c.words.append(_branch(6, 11, 12))
            c.add(7, 64)
            c.li(6, 0)
            c.r("add", 6, 6, 7)
        _shl(c, 11, 6, 9)
        c.r("add", 11, 11, 4)
        c.li(7, 768)
        c.r("mul", 13, 6, 7)
        c.r("add", 13, 13, 5)
        _ring_pointers(c)
        with c.loop(7, 16):
            for j in range(6):
                c.i("ld", 14 + j, (13, 10, 27)[j // 2], 8 * (j % 2))
            for j in range(3):
                c.i("ld", 22 + j, 11, 8 * j)
            _taps(c, True, keep_current=True, taps=range(3))
            out4(c, 12, (26, 27, 28, 29))
            for reg in (13, 10, 27):
                c.add(reg, 48)
            c.add(11, 32)
    _shared_history(c, 3)
    _shl(c, 9, 9, 8)
    c.r("add", 3, 3, 9)
    c.li(12, _HISTORY + 768)
    with c.loop(7, 4):
        for j in range(8):
            c.i("ld", 14 + j, 12, j * 8)
        for j in range(8):
            _sd(c, 14 + j, 3, j * 8)
        c.add(12, 64)
        c.add(3, 64)
    return tuple(c.words)


def history_streams(modules, streams, local_values, workspace_size):
    """The history, position and weights must survive all four projection stores."""
    from .qwen35_vp import workspace

    if workspace_size < workspace(256):
        return set()

    def span(t):
        addr = t.buffer().ipu
        return addr, addr + t.info.size

    result = set()
    for j in local_values:
        i = j - 4
        if i < 0 or streams.get(i) != 4:
            continue
        m = modules[j]
        reads = [
            span(m.get_dev_input("w")),
            span(m.get_dev_input("position")),
            span(m.get_dev_output("conv_state")),
        ]
        writes = [span(p.get_dev_output("y")) for p in modules[i:j]]
        if not any(a < d and c < b for a, b in reads for c, d in writes):
            result.add(i)
    return result


def schedule_history(blobs, streams, candidates, dots, workers, trimmed):
    """Bind the producer and its immediate consumer only as a matched pair."""
    from .qwen35_conv import normalized_conv
    from .qwen35_layout import product

    opts = dict(ring=True, packed_qk=True, local_v=True, local_k=True, folded=True)
    expected = normalized_conv(**opts)
    full = product(2048, resident=True, strided=True, burst=True)
    out = list(blobs)
    active = set()
    for i, n in streams.items():
        if (
            n == 4
            and i in candidates
            and i not in workers
            and i not in trimmed
            and i + 5 in dots
            and blobs[i] == full
            and blobs[i + 4] == expected
        ):
            out[i + 4] = normalized_conv(**opts, precomputed=True)
            active.add(i)
    return out, active
