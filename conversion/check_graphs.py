"""Check Qwen3.5-0.8B readhmm JSON against the intended compilation settings."""

import argparse
import json
from pathlib import Path


def expect(label, value, expected):
    if value != expected:
        raise ValueError(f"{label}: expected {expected}, got {value}")


def check_graph(graph, phase, context, blocks, batch=1):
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
        return {}
    expected = {
        f"model_layers_{layer}_self_attn_{kind}cache_input"
        for layer in range(blocks)
        for kind in ("k", "v")
    }
    kv = {name for name in inputs if name.endswith(("_kcache_input", "_vcache_input"))}
    expect("KV inputs", kv, expected)
    for name in kv:
        expect(name, inputs[name]["shape"], [1, 2, context, 256])
        expect(name, inputs[name]["dtype"], "INT16")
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
    return {
        name: (t["shape"], t["dtype"], t["stride"])
        for name, t in inputs.items()
        if name in kv or name in states or name in conv
    }


def check_pair(prefill, decode, context, blocks):
    first = check_graph(prefill, "prefill", context, blocks)
    second = check_graph(decode, "decode", context, blocks)
    expect("shared input names", set(second), set(first))
    for name in first:
        expect(name, second[name], first[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("context", type=int)
    parser.add_argument("--part", choices=("full", "first-block"), default="full")
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    blocks = 6 if args.part == "full" else 1

    def read(phase):
        return json.loads(
            (args.directory / f"{phase}.json").read_text(encoding="utf-8")
        )

    if args.batch > 1:
        check_graph(read("decode"), "decode", args.context, blocks, args.batch)
        print(f"Decode input has {args.batch} lanes. Runtime compatibility untested.")
    else:
        check_pair(read("prefill"), read("decode"), args.context, blocks)
        kv_bytes = blocks * 2 * 2 * args.context * 256 * 2
        print(
            f"Verified {4 * blocks} layers, context {args.context}, INT16 KV {kv_bytes} bytes"
        )


if __name__ == "__main__":
    main()
