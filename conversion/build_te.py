"""Generate a standalone 2048-square XH2 G32E8 MatMul for the project runtime."""

import argparse
from pathlib import Path

from .build_generated import dims, package
from inference.xh2_te import MATRIX_BYTES, N, WORK_BYTES
from inference.xh2_te_codegen import generate


def _matrix(name):
    stride = (MATRIX_BYTES, 2 * N, 2)
    block = (1, 1, 128 if name == "y" else 256)
    if name == "b":
        stride = (MATRIX_BYTES, 2, 2 * N)
        block = (1, 256, 1)
    return {
        0: 5,
        1: 4098,
        2: name,
        3: dims((1, N, N)),
        4: MATRIX_BYTES,
        5: dims(stride),
        6: dims(block),
        8: 0,
    }


def build():
    image, code_size = generate()
    return package(
        "m53_te_matmul_2048",
        image,
        *map(_matrix, "aby"),
        cores=2,
        workspace=WORK_BYTES,
        code_size=code_size,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = build()
        with args.output.open("xb") as f:
            f.write(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
