"""Build one phase of the 48-layer mixed-precision Qwen3 MoE model."""

import argparse
import json
from pathlib import Path
import subprocess


def lane_count(phase, batch):
    if batch not in (1, 4) or phase not in ("prefill", "decode"):
        raise ValueError("Expected batch 1 or 4 and a known graph phase")
    return 1 if phase == "prefill" else batch


def verify(info, phase, context, batch=1):
    lanes = lane_count(phase, batch)
    attrs = info["info"]
    msg = json.loads(attrs["custom_msg"])
    if (
        attrs["target"] != "xh2"
        or attrs["core_num"] != 2
        or msg["ndevice"] != 1
        or msg["llm_batch"] != lanes
        or msg["context_length"] != context
        or msg["is_prefill"] != (phase == "prefill")
        or info["output"][0]["shape"] != [lanes, 1, 151936]
    ):
        raise ValueError("Invalid graph settings")
    inputs = {p["name"]: p for p in info["input"]}
    expected = 1 + lanes * (2 + 2 * 48)
    if (
        len(inputs) != expected
        or len(info["input"]) != expected
        or "input_1" not in inputs
    ):
        raise ValueError("Unexpected graph signature")
    if inputs["input_1"]["shape"] != [lanes, 256 if phase == "prefill" else 1, 2048]:
        raise ValueError("Wrong embedding shape")
    for lane in range(lanes):
        suffix = f"_batch{lane}" if lane else ""
        for name in ("valid_length", "current_length"):
            if name + suffix not in inputs:
                raise ValueError(name + suffix)
        for i in range(48):
            for kind in "kv":
                key = f"model_layers_{i}_self_attn_{kind}cache_input{suffix}"
                if (
                    key not in inputs
                    or inputs[key]["shape"] != [1, 4, context, 128]
                    or inputs[key]["dtype"] != "INT8"
                ):
                    raise ValueError(key)


def build(directory, phase, context, jobs, common, batch=1):
    from hmatc.exec.xh2_exec import Xh2Exec

    meta = json.loads((directory / "meta.json").read_text())
    if meta["kv_cache"]["num_decoder_layers"] != 48:
        raise ValueError("Expected 48 layers")
    target = directory / f"build-{context}" / phase
    target.mkdir(parents=True)
    name = f"qwen3_30b_a3b_{phase}"
    Xh2Exec.build_from_hmonnx(
        output=str(target),
        ncore=2,
        parallel_jobs=jobs,
        hmonnx=str(directory / meta[phase + "_onnx"]),
        hmm_name=name,
        llm_batch=lane_count(phase, batch),
        flash_attn=2,
        context_length=context,
        ndevice=1,
        llm_opt=True,
        enable_common_subgraph=common,
        is_prefill=phase == "prefill",
        prefill_length=256 if phase == "prefill" else None,
    )
    hmm = target / (name + ".hmm")
    info = json.loads(
        subprocess.check_output(
            ["readhmm", "--input", "--output", "--mem_usage", str(hmm)]
        )
    )
    verify(info, phase, context, batch)
    hmm.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print("Verified", phase, info["mem_usage"]["total"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("phase", choices=["decode", "prefill"])
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--common", action="store_true")
    parser.add_argument("--batch", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    build(
        args.directory.resolve(),
        args.phase,
        args.context,
        args.jobs,
        args.common,
        args.batch,
    )
