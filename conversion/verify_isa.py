"""Optional Capstone cross-check over the measured single-operator code ranges."""

import argparse
import json
from pathlib import Path

from inference.hmm_executable import inspect_file
from inference.xh2_isa import decode
from inference.xh2_ops import code_extent


ALIASES = {
    "csrrs": "csrr",
    "csrrw": "csrw",
    "bge": "blez",
    "blt": "bgtz",
    "addi": "mv",
    "jal": "j",
    "bne": "bnez",
    "beq": "beqz",
    "jalr": "ret jr",
    "sltiu": "seqz",
    "sub": "neg",
    "xori": "not",
    "sltu": "snez",
    "addiw": "sext.w",
}


def verify(path):
    import capstone as cs

    md = cs.Cs(cs.CS_ARCH_RISCV, cs.CS_MODE_RISCV64)
    elf = inspect_file(path, full=True, hashes=True)[path.name]["elf"]
    with path.open("rb") as f:
        f.seek(elf["upload_file_offset"])
        image = f.read(elf["upload_bytes"])
    base, end, funcs = code_extent(elf, image)
    standard = branches = custom = system = 0
    for off in range(0, end - base, 4):
        raw = image[off : off + 4]
        ins = decode(int.from_bytes(raw, "little"))
        if ins.op == "custom":
            custom += 1
            continue
        if ins.op == "system_ext":
            system += 1
            continue
        addr = base + off
        other = next(md.disasm(raw, addr), None)
        if (
            not other
            or other.size != 4
            or (
                other.mnemonic != ins.op
                and other.mnemonic not in ALIASES.get(ins.op, "").split()
            )
        ):
            raise ValueError(f"Instruction mismatch at {addr:#x}")
        if ins.op.startswith("b") or ins.op == "jal":
            if int(other.op_str.split(",")[-1], 0) != ins.imm:
                raise ValueError(f"Displacement mismatch at {addr:#x}")
            branches += 1
        standard += 1
    return dict(
        file=path.name,
        boundary="symbols" if funcs else "candidate",
        upload_sha256=elf["upload_sha256"],
        capstone=cs.__version__,
        standard=standard,
        displacements=branches,
        excluded_custom=custom,
        excluded_system=system,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        print(json.dumps(verify(path)))
