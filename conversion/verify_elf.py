"""Cross-check XH2 payloads against GNU readelf, using temporary files."""

import argparse
import json
import mmap
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from inference.hmm_executable import graphs, inspect_file
from inference.xh2_elf import digest


def verify(path):
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "images"
        result = inspect_file(path, full=True, hashes=True, export=dest)
        for member, child, graph in graphs(result):
            elf = graph["elf"]
            image = dest / elf["export"]
            text = subprocess.check_output(
                ["readelf", "-W", "-h", "-l", "-S", "-s", str(image)],
                env=dict(os.environ, LC_ALL="C"),
                text=True,
            )
            header = {}
            for line in text.splitlines():
                key, _, value = line.strip().partition(":")
                header[key] = value.strip()
            for field, expected in (
                ("Entry point address", elf["entry"]),
                ("Number of program headers", len(elf["programs"])),
                ("Number of section headers", len(elf["sections"])),
            ):
                if int(header[field], 0) != expected:
                    raise ValueError(f"readelf header mismatch for {field}")
            loads = [
                s.split() for s in text.splitlines() if s.strip().startswith("LOAD ")
            ]
            expected = elf["programs"][elf["load_index"]]
            if len(loads) != 1 or [int(x, 16) for x in loads[0][1:6]] != [
                expected[k]
                for k in ("offset", "address", "physical", "bytes", "memory_bytes")
            ]:
                raise ValueError("readelf LOAD mismatch")
            for i, sec in enumerate(elf["sections"]):
                found = re.search(rf"^\s*\[\s*{i}\]\s+(.*)$", text, re.M)
                if not found:
                    raise ValueError(f"Missing readelf section {i}")
                columns = found[1].split()
                if sec["name"] and columns.pop(0) != sec["name"]:
                    raise ValueError("readelf section name mismatch")
                if [int(x, 16) for x in columns[1:4]] != [
                    sec[k] for k in ("address", "offset", "bytes")
                ]:
                    raise ValueError(f"readelf section extent mismatch at {i}")
            symbols = re.findall(
                r"^\s*(\d+):\s+([0-9a-f]+)\s+(0x[0-9a-f]+|\d+)\s+(\w+)\s+\w+\s+\w+\s+\w+[ \t]*(.*)$",
                text,
                re.M,
            )
            if len(symbols) != elf["symbol_count"]:
                raise ValueError("readelf symbol count differs")
            for (index, addr, size, kind, name), sym in zip(
                symbols, elf["symbols"], strict=True
            ):
                if (int(addr, 16), int(size, 0), kind == "FUNC", name.strip()) != (
                    sym["address"],
                    sym["bytes"],
                    sym["type"] == 2,
                    sym["name"],
                ):
                    raise ValueError(f"readelf symbol mismatch at {index}")
            with (
                image.open("rb") as source,
                mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data,
            ):
                if (
                    len(data) != elf["bytes"]
                    or digest(data, 0, len(data)) != elf["elf_sha256"]
                ):
                    raise ValueError("Exported ELF differs from original")
                if (
                    digest(data, int(loads[0][1], 16), int(loads[0][4], 16))
                    != elf["upload_sha256"]
                ):
                    raise ValueError("Exported LOAD differs from original")
            yield dict(
                file=path.name,
                member=member,
                child=child,
                elf_sha256=elf["elf_sha256"],
                symbols=len(symbols),
                upload_sha256=elf["upload_sha256"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        for row in verify(path):
            print(json.dumps(row), flush=True)
