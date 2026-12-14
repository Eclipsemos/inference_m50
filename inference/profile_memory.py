"""Sample board DDR during Qwen3.5 loading and measure the shared KV tensors."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from chat import Chat, encode_prompt
from engine import QwenEngine
from houmo_gguf import HoumoGGUF


def free_memory(device):
    text = subprocess.check_output(
        ["hm_smi", "-d", str(device), "-a"], text=True, timeout=20
    )
    matches = re.findall(r"DDR_Memory_Free\s*:\s*([\d.]+)\s*MB", text)
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one DDR_Memory_Free value in MB")
    return float(matches[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    model = HoumoGGUF(args.model)
    chat = Chat(model)
    ids = encode_prompt(chat.tokenizer, "请简要介绍太阳系的八颗行星。")
    baseline = free_memory(args.device)
    samples = {}

    def sample(stage):
        samples[stage] = round(baseline - free_memory(args.device), 2)

    engine = QwenEngine(model, args.device, on_load=sample)
    sample("bound")
    kv = []
    for index in range(engine.prefill.get_num_inputs()):
        name = engine.prefill.get_input_name(index)
        if not name.endswith(("_kcache_input", "_vcache_input")):
            continue
        tensor = engine.prefill.get_dev_input(name)
        info = tensor.info
        kv.append(
            dict(
                name=name,
                dtype=str(info.dtype),
                shape=list(info.shape),
                bytes=int(info.mem_size),
            )
        )
    if not kv:
        raise ValueError("No KV tensors found")
    total = sum(t["bytes"] for t in kv)
    for cache in (False, True):
        tokens = list(engine.generate(ids, chat.stop_ids, 32, cache=cache))
        if not tokens:
            raise ValueError("Empty output")
        sample("with_checkpoint" if cache else "generated")
    print(
        json.dumps(
            dict(
                model=args.model.name,
                device=args.device,
                context=model.info["context_length"],
                free_before_mb=baseline,
                ddr_delta_mb=samples,
                kv_bytes=total,
                tensors=kv,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
