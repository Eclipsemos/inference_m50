"""Create an isolated Qwen3.5-0.8B export workflow from the ModelZoo recipe."""

import argparse
from copy import deepcopy
from pathlib import Path


def flash_config(bits):
    # The XH2 1.5 frontend requires p_bits=8. Keep Q and S at 16 for both runs.
    if bits not in (8, 16):
        raise ValueError("Expected 8 or 16 KV bits")
    return dict(enable=True, q_bits=16, k_bits=bits, v_bits=bits, s_bits=16, p_bits=8)


def verify_export(directory, bits, first_block):
    import onnx

    expected = flash_config(bits)
    del expected["enable"]
    count = 1 if first_block else 6
    for phase in ("prefill", "decode"):
        (path,) = (directory / phase).glob("*.onnx")
        model = onnx.load(path, load_external_data=False)
        nodes = [n for n in model.graph.node if n.op_type == "FlashAttention"]
        if len(nodes) != count:
            raise ValueError(
                f"{phase}: expected {count} FlashAttention nodes, found {len(nodes)}"
            )
        for node in nodes:
            actual = {
                a.name: onnx.helper.get_attribute_value(a)
                for a in node.attribute
                if a.name in expected
            }
            if actual != expected:
                raise ValueError(
                    f"{phase}/{node.name}: expected {expected}, got {actual}"
                )
        print(f"{phase}: verified {count} FlashAttention nodes with {expected}")


def configure(source, *, first_block=False, kv_bits=None):
    config = deepcopy(source)
    model = config["export"]["model"]
    if model["model_name"] != "qwen3_5_0_8b" or model["only_first_block"] is not False:
        raise ValueError("Expected the complete Qwen3.5-0.8B workflow")
    model["only_first_block"] = first_block
    if kv_bits is not None:
        if (
            not model["use_cache"]
            or model["quant_scheme"]["quant_type"] != "w8a16h1_sefp"
        ):
            raise ValueError("Expected the W8A16 recipe with caching enabled")
        model["flash_attention"] = flash_config(kv_bits)
    return config


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-block", action="store_true")
    parser.add_argument("--kv-bits", type=int, choices=(8, 16))
    args = parser.parse_args()
    config = configure(
        yaml.safe_load(args.source.read_text(encoding="utf-8")),
        first_block=args.first_block,
        kv_bits=args.kv_bits,
    )
    with args.output.open("x", encoding="utf-8") as output:
        yaml.safe_dump(config, output, sort_keys=False)


if __name__ == "__main__":
    main()
