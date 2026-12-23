"""Generate an XH2 G32E8 MatMul that fits one native tile."""

import argparse
from pathlib import Path

from .build_generated import dims, package
from .xh2_scalar import tensor
from inference.xh2_te import N, LARGE
from inference.xh2_te_codegen import assemble


def _matrix(name, n, shape, *, trim_rows=False):
    size = 2 * n * (max(4, shape[0]) if trim_rows and name != "b" else n)
    stride = (size, 2 * n, 2)
    block = (1, 1, 128 if name == "y" else 256)
    if name == "b":
        stride = (size, 2, 2 * n)
        block = (1, 256, 1)
    return {
        0: 5,
        1: 4098,
        2: name,
        3: dims((1, *shape)),
        4: size,
        5: dims(stride),
        6: dims(block),
        8: 0,
    }


def build(n=N):
    if type(n) is not int or n not in (N, LARGE):
        raise ValueError("Expected native tile size 2048 or 4096")
    return build_shape(n, n, n)


def build_shape(
    m,
    k,
    n,
    *,
    narrow=False,
    local_rows=False,
    prepacked=False,
    trim_rows=False,
    direct=False,
    formatted=False,
    resident=False,
    strided=False,
    burst=False,
    split_columns=False,
):
    """Keep native row pitch. Optionally allocate only the rows touched by DMA."""
    if any(type(d) is not int or not 1 <= d <= LARGE for d in (m, k, n)):
        raise ValueError(
            "One HMM requires M, K and N in 1..4096. Use MatMulPlan for larger shapes"
        )
    tile = N if max(m, k, n) <= N else LARGE
    image, code_size, functions = assemble(
        tile,
        rows=m if narrow else None,
        local_rows=local_rows,
        prepacked=prepacked,
        trim_rows=trim_rows,
        direct_cols=n if direct else None,
        formatted=formatted,
        resident=resident,
        strided=strided,
        burst=burst,
        staged=split_columns,
        split_columns=split_columns,
    )
    shapes = ((m, k), (k, n), (m, n))
    return package(
        "m64_te_rows_2048"
        if narrow
        else "m53_te_matmul_2048"
        if tile == N and m == k == n == N
        else f"m54_te_matmul_{tile}",
        image,
        *(
            tensor("b", ((n + 1023) // 1024, 4, 2048, 4, 64), "int8")
            if name == "b" and direct
            else tensor("b", (2, 4, 8, 1024, 64), "int8")
            if name == "b" and prepacked
            else _matrix(name, tile, shape, trim_rows=trim_rows)
            for name, shape in zip("aby", shapes, strict=True)
        ),
        cores=2,
        workspace=tile * tile,
        code_size=code_size,
        functions=functions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--size", type=int, choices=[N, LARGE], default=N)
    group.add_argument("--shape", type=int, nargs=3, metavar=("M", "K", "N"))
    parser.add_argument(
        "--local-rows",
        action="store_true",
        help="Keep short input rows on each core (requires --narrow)",
    )
    parser.add_argument(
        "--narrow",
        action="store_true",
        help="Specialize --shape for 1, 4, 8, 16, 32 or 64 rows",
    )
    parser.add_argument(
        "--trim-rows",
        action="store_true",
        help="Limit A and Y to active rows (requires --local-rows)",
    )
    args = parser.parse_args()
    try:
        if args.trim_rows and not args.local_rows:
            parser.error("--trim-rows requires --local-rows")
        if args.local_rows and not args.narrow:
            parser.error("--local-rows requires --narrow")
        if args.narrow and not args.shape:
            parser.error("--narrow requires --shape")
        data = (
            build_shape(
                *args.shape,
                narrow=args.narrow,
                local_rows=args.local_rows,
                trim_rows=args.trim_rows,
            )
            if args.shape
            else build(args.size)
        )
        with args.output.open("xb") as f:
            f.write(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
