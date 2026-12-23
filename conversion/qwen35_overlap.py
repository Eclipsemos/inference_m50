"""Overlap selection from a previous shard with the next independent projection."""

from functools import lru_cache
from inference.xh2_te_codegen import _emit, Instruction
from .qwen35_greedy import top, SIZES, _top_kernel


@lru_cache(None)
def workers(start, paired):
    # The linked IO table in x3 points to the next projection. The previous
    # descriptor is the top operation. x4 selects the logical stripe.
    words = _top_kernel(SIZES, start, paired).words
    body = [_emit(Instruction("ld", 6, 3, None, -8))]
    for w in words[3:]:
        if w == _emit(Instruction("csrrs", 28, 0, None, 0xCF2)):
            w = _emit(Instruction("addi", 28, 4, None, 0))
        body.append(w)
    return tuple(body)


@lru_cache(None)
def relative_worker():
    """Select a local ID, then add the shard base from x17 at the final store."""
    body = workers(0, True)
    if body[-1] != (27 << 20 | 14 << 15 | 2 << 12 | 0x23):
        raise ValueError("Expected paired selection to store the ID from x27")
    return (*body[:-1], _emit(Instruction("add", 27, 27, 17)), body[-1])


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
