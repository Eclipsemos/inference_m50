"""Measure XH2 load stages, shared KV, graph submission and completion."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from time import perf_counter_ns

from chat import Chat, encode_prompt
from engine import QwenEngine
from houmo_gguf import HoumoGGUF
from m50_runtime import get_runtime


def free_memory(device):
    runtime = get_runtime()
    if getattr(runtime, "BACKEND", None) == "Xh2Driver":
        return runtime.free_bytes(device) / (1 << 20)
    text = subprocess.check_output(
        ["hm_smi", "-d", str(device), "-a"], text=True, timeout=20
    )
    matches = re.findall(r"DDR_Memory_Free\s*:\s*([\d.]+)\s*MB", text)
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one DDR_Memory_Free value in MB")
    return float(matches[0])


class TimedModule:
    """Split blocking stock calls into submit and wait, only during profiling."""

    def __init__(self, module):
        self.module = module
        self.samples = []

    def __getattr__(self, key):
        return getattr(self.module, key)

    def run(self, *, sync):
        if not sync:
            raise ValueError("Expected a blocking stock call")
        start = perf_counter_ns()
        self.module.run(sync=False)
        submitted = perf_counter_ns()
        self.module.sync()
        end = perf_counter_ns()
        self.samples.append(dict(submit_ns=submitted - start, wait_ns=end - submitted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--managed-kv", action="store_true")
    parser.add_argument(
        "--trace", action="store_true", help="Measure async submit and sync separately"
    )
    args = parser.parse_args()
    model = HoumoGGUF(args.model)
    chat = Chat(model)
    ids = encode_prompt(chat.tokenizer, "请简要介绍太阳系的八颗行星。")
    baseline = free_memory(args.device)
    samples = {}
    elapsed = {}
    last = perf_counter_ns()

    def sample(stage):
        nonlocal last
        elapsed[stage] = round((perf_counter_ns() - last) / 1e6, 3)
        samples[stage] = round(baseline - free_memory(args.device), 2)
        last = perf_counter_ns()

    engine = QwenEngine(model, args.device, on_load=sample, managed_kv=args.managed_kv)
    sample("bound")
    if args.trace:
        engine.prefill = TimedModule(engine.prefill)
        engine.decode = TimedModule(engine.decode)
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
    traces = {}
    reference = None
    last = perf_counter_ns()
    for cache in (False, True):
        tokens = list(engine.generate(ids, chat.stop_ids, 32, cache=cache))
        if not tokens:
            raise ValueError("Empty output")
        if reference is not None and reference != tokens:
            raise ValueError("Generation changed with cache enabled")
        reference = tokens
        stage = "with_checkpoint" if cache else "generated"
        sample(stage)
        if args.trace:
            traces[stage] = dict(
                prefill=engine.prefill.samples, decoder=engine.decode.samples
            )
            engine.prefill.samples = []
            engine.decode.samples = []
    print(
        json.dumps(
            dict(
                model=args.model.name,
                device=args.device,
                context=model.info["context_length"],
                free_before_mb=baseline,
                ddr_delta_mb=samples,
                stage_ms=elapsed,
                runtime=engine.runtime_name,
                plan={k: v for k, v in engine.plan.items() if k != "slots"}
                if engine.plan
                else None,
                tokens=reference,
                trace=traces,
                kv_bytes=total,
                tensors=kv,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
