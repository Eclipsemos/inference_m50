"""Plan and bind one XH2 prefill/decoder pair. Offline inspection needs no SDK."""

import argparse
import json
from pathlib import Path
import struct

if __package__:
    from .hmm import inspect_model
    from .hmm_weights import map_weights
else:
    from hmm import inspect_model
    from hmm_weights import map_weights


def _cache(graph):
    inputs = graph["input"]
    sizes = graph["mem_usage"]["inout"]
    tensors = {}
    for info, size in zip(inputs, sizes[: len(inputs)], strict=True):
        name = info["name"]
        if name.startswith("model_layers_"):
            if name in tensors or not size or len(info["shape"]) != 4:
                raise ValueError(f"Invalid cache input {name}")
            tensors[name] = (info, size)
    return tensors


def layout(prefill, decoder, shared_weights):
    """Count both modules, one shared KV region and one copy of referenced weights."""
    cache = _cache(prefill)
    targets = _cache(decoder)
    if not cache:
        raise ValueError("Missing prefill cache")
    slots = {}
    cursor = 0
    for name, (info, size) in cache.items():
        if targets.get(name) != (info, size):
            raise ValueError(f"Decoder cache layout differs for {name}")
        # HMM IO spans can include tail padding beyond the logical shape.
        cursor = (cursor + 255) & ~255
        slots[name] = dict(
            offset=cursor,
            size=size,
            dtype=info["dtype"],
            shape=info["shape"],
            stride=info["stride"],
        )
        cursor += size
    arena = (cursor + 255) & ~255
    kv = sum(slot["size"] for slot in slots.values())
    first, second = (g["mem_usage"] for g in (prefill, decoder))
    if not 0 <= shared_weights <= second["weights"]:
        raise ValueError("Invalid external weight size")
    pre = first["total"] - kv
    dec = second["total"] - kv - shared_weights
    # Keep the M4.5 sum for comparison. TCIM 1.5.0 shares the larger
    # workspace when both serial modules use one WeightManager.
    workspaces = [sum(g["workspace"]) for g in (first, second)]
    pair = pre + dec + arena
    return dict(
        prefill_bytes=pre,
        decoder_bytes=dec,
        shared_weight_bytes=shared_weights,
        kv_bytes=kv,
        arena_bytes=arena,
        pair_bytes=pair,
        workspace_bytes=workspaces,
        shared_workspace_bytes=max(workspaces),
        serial_pair_bytes=pair - min(workspaces),
        extra_decoder_caches=len(targets) - len(cache),
        slots=slots,
    )


def plan_pair(path):
    pre, dec = (inspect_model(path, name) for name in ("prefill.hmm", "decoder.hmm"))
    if "models" in pre or "models" in dec:
        raise ValueError("Managed KV requires a single-device HMM0 pair")
    weights = map_weights(path)["summary"]
    return layout(pre, dec, weights["external_bytes"])


def bind_pair(runtime, device, plan, prefill, decoder):
    """Bind both modules to one stream and one device allocation per engine."""
    import numpy as np

    infos = {}
    for name, slot in plan["slots"].items():
        for module in (decoder, prefill):
            info = module.get_input_info(name)
            if (
                list(info.shape) != slot["shape"]
                or list(info.stride) != slot["stride"]
                or np.dtype(info.dtype).name.upper() != slot["dtype"]
                or not 0 < info.mem_size <= slot["size"]
            ):
                raise ValueError(f"Runtime cache layout differs for {name}")
            infos[name] = info
    stream = runtime.Stream(True)
    prefill.set_stream(stream)
    decoder.set_stream(stream)
    arena = runtime.Buffer.allocate(plan["arena_bytes"], device)
    for name, slot in plan["slots"].items():
        tensor = arena.tensor(infos[name], slot["offset"], slot["size"])
        prefill.bind_cache(name, tensor)
        decoder.bind_cache(name, tensor)
    # The native modules retain the stream, tensor views and their parent buffer.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    try:
        plan = plan_pair(args.model)
    except (OSError, ValueError, struct.error) as exc:
        parser.error(str(exc))
    if args.summary:
        plan["cache_count"] = len(plan.pop("slots"))
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
