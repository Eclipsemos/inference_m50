"""Compile the Qwen3.5 decode graph independently to test TCIM llm_batch."""

import argparse
from pathlib import Path


def main():
    from hmatc.exec.xh2_exec import Xh2Exec
    from hmatc.utils.utils import find_hmonnx_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("context", type=int)
    parser.add_argument("batch", type=int)
    parser.add_argument("jobs", type=int)
    parser.add_argument("flash", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    args.output.mkdir()
    Xh2Exec.build_from_hmonnx(
        output=str(args.output),
        ncore=2,
        parallel_jobs=args.jobs,
        hmonnx=find_hmonnx_file(str(args.decode)),
        hmm_name="qwen3.5-0.8b_decode",
        llm_batch=args.batch,
        flash_attn=args.flash if args.context >= 2048 else 0,
        context_length=args.context,
        ndevice=1,
        enable_xh2_stable_output=False,
        llm_opt=True,
    )


if __name__ == "__main__":
    main()
