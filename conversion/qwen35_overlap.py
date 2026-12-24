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
