"""Create an isolated Qwen3.5-0.8B export workflow from the ModelZoo recipe."""

import argparse
from copy import deepcopy
from pathlib import Path


def configure(source, *, first_block=False, kv_bits=None):
    config = deepcopy(source)
    model = config["export"]["model"]
    if model["model_name"] != "qwen3_5_0_8b" or model["only_first_block"] is not False:
        raise ValueError("Expected the complete Qwen3.5-0.8B workflow")
    model["only_first_block"] = first_block
    if kv_bits is not None:
        if kv_bits not in (8, 16):
            raise ValueError("Expected 8 or 16 KV bits")
        if (
            not model["use_cache"]
            or model["quant_scheme"]["quant_type"] != "w8a16h1_sefp"
        ):
            raise ValueError("Expected the W8A16 recipe with caching enabled")
        # Specify all five fields. Otherwise the operator defaults Q to 8 bits.
        model["flash_attention"] = dict(
            enable=True, q_bits=16, k_bits=kv_bits, v_bits=kv_bits, s_bits=16, p_bits=16
        )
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
