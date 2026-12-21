"""Check Qwen3.5-0.8B GGUF or readhmm JSON against the intended compilation settings."""

import argparse
import json
from pathlib import Path
import sys


def expect(label, value, expected):
    if value != expected:
        raise ValueError(f"{label}: expected {expected}, got {value}")


def check_kv(graph, context, blocks, bits):
    """Check the dense K and V byte layouts used by the XH2 Qwen3.5 engine."""
    if bits not in (8, 16):
        raise ValueError("Expected 8 or 16 KV bits")
    width = bits // 8
    size = 2 * context * 256 * width
    expected = {
        f"model_layers_{layer}_self_attn_{kind}cache_input"
        for layer in range(blocks)
        for kind in ("k", "v")
    }
    seen = set()
    key_layouts = set()
    for index, t in enumerate(graph["input"]):
        name = t["name"]
        if not name.endswith(("_kcache_input", "_vcache_input")):
            continue
        if name in seen:
            raise ValueError(f"Duplicate KV tensor {name}")
        seen.add(name)
        expect(name, t["shape"], [1, 2, context, 256])
        expect(name, t["dtype"], f"INT{bits}")
        # MatMul exports transpose K. Explicit FlashAttention may store
        # K in token-major order like V. Both require matching strides.
        if name.endswith("_kcache_input") and t["stride"][2] == width:
            tail = [width, context * width]
            block = [256 // width, 1]
        else:
            tail = [256 * width, width]
            block = [1, 256 // width]
        expect(f"{name} stride", t["stride"], [size, size // 2, *tail])
        expect(f"{name} layout", t["block_layout"], [1, 1, *block])
        if name.endswith("_kcache_input"):
            key_layouts.add(tuple(tail))
        if "mem_usage" in graph:
            expect(f"{name} bytes", graph["mem_usage"]["inout"][index], size)
    expect("KV inputs", seen, expected)
    expect("uniform K layout", len(key_layouts), 1)
    return size * len(seen)


def check_graph(graph, phase, context, blocks, batch=1, *, kv_bits=16):
    info = graph["info"]
    custom = json.loads(info["custom_msg"])
    prefill = phase == "prefill"
    expect("graph", info["name"], f"qwen3.5-0.8b_{phase}")
    expect("target", info["target"], "xh2")
    expect("cores", info["core_num"], 2)
    expect("devices", custom["ndevice"], 1)
    expect("phase", custom["is_prefill"], prefill)
    expect("context", custom["context_length"], context)
    expect("llm_batch", custom["llm_batch"], batch)
    if prefill:
        expect("prefill_length", custom["prefill_length"], 256)
    inputs = {t["name"]: t for t in graph["input"]}
    expect("unique inputs", len(inputs), len(graph["input"]))
    expect("input_1", inputs["input_1"]["shape"], [batch, 256 if prefill else 1, 1024])
    outputs = {t["name"]: t for t in graph["output"]}
    expect("logits", outputs["logits"]["shape"], [batch, 1, 248320])
    if batch > 1:
        # The compiler may use separate KV inputs per lane. This is a
        # decode-only probe, with no claim of compatible state binding.
        return {}, None
    kv_bytes = check_kv(graph, context, blocks, kv_bits)
    kv = {name for name in inputs if name.endswith(("_kcache_input", "_vcache_input"))}
    states = {n for n in inputs if n.startswith("past_recurrent_state_")}
    expect(
        "linear layers",
        states,
        {f"past_recurrent_state_{i}" for i in range(3 * blocks)},
    )
    conv = {n for n in inputs if n.startswith("past_conv_cache_")}
    expect(
        "split conv inputs",
        conv,
        {f"past_conv_cache_{k}_{i}" for i in range(3 * blocks) for k in "qkv"},
    )
    shared = {
        name: (t["shape"], t["dtype"], t["stride"])
        for name, t in inputs.items()
        if name in kv or name in states or name in conv
    }
    return shared, kv_bytes


def check_pair(prefill, decode, context, blocks, *, kv_bits=16):
    first, size = check_graph(prefill, "prefill", context, blocks, kv_bits=kv_bits)
    second, decode_size = check_graph(
        decode, "decode", context, blocks, kv_bits=kv_bits
    )
    expect("KV bytes", decode_size, size)
    expect("shared input names", set(second), set(first))
    for name in first:
        expect(name, second[name], first[name])
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="GGUF file or directory of readhmm JSON"
    )
    parser.add_argument("context", type=int)
    parser.add_argument("--part", choices=("full", "first-block"), default="full")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--kv-bits", type=int, choices=(8, 16), default=16)
    args = parser.parse_args()
    blocks = 6 if args.part == "full" else 1
    if args.source.is_file() and not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    def read(phase):
        if args.source.is_file():
            from inference.hmm import inspect_model

            entry = "decoder.hmm" if phase == "decode" else "prefill.hmm"
            graph = inspect_model(args.source, entry)
            if "models" in graph:
                parser.error("Expected a single-device HMM0 graph")
            return graph
        return json.loads((args.source / f"{phase}.json").read_text(encoding="utf-8"))

    if args.batch > 1:
        if args.kv_bits != 16:
            parser.error("Multi-lane probes cannot verify KV precision")
        check_graph(read("decode"), "decode", args.context, blocks, args.batch)
        print(f"Decode input has {args.batch} lanes. Runtime compatibility untested.")
    else:
        kv_bytes = check_pair(
            read("prefill"), read("decode"), args.context, blocks, kv_bits=args.kv_bits
        )
        print(
            f"Verified {4 * blocks} layers, context {args.context}, INT{args.kv_bits} KV {kv_bytes} bytes"
        )


if __name__ == "__main__":
    main()
