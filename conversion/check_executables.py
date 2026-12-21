"""Produce a compact, reproducible structural inventory of XH2 executables."""

import argparse
import json
from pathlib import Path

from inference.hmm_executable import graphs, inspect_file


def check(layout):
    if (
        layout["unknown_slots"]
        or layout["bytes_by_kind"].get("unassigned")
        or sum(x["bytes"] for x in layout["ranges"]) != layout["bytes"]
        or sum(layout["bytes_by_kind"].values()) != layout["bytes"]
    ):
        raise ValueError(f"Incomplete byte coverage at {layout['file_offset']}")


def inventory(paths):
    for path in paths:
        result = inspect_file(path, full=True, hashes=True)
        for name, child, g in graphs(result):
            outer = result[name]
            check(outer["layout"])
            check(g["layout"])
            elf = g["elf"]
            if sum(x["bytes"] for x in elf["ranges"]) != elf["bytes"] or any(
                x["kind"] == "unassigned" for x in elf["ranges"]
            ):
                raise ValueError(f"Unassigned ELF bytes in {path.name}/{name}")
            d = g["execution"]
            row = dict(
                file=path.name,
                member=name,
                child=child,
                name=d["name"],
                graph_bytes=g["layout"]["bytes"],
                weight_count=d["weight_count"],
                external_count=d["external_count"],
                weight_names=g["weight_names"],
                shared_tails=g["layout"]["shared_descriptor_tails"],
                marker=g["marker"],
                extensions=g["extensions"],
                elf_offset=elf["file_offset"],
                elf_bytes=elf["bytes"],
                reencoded_bytes=elf["reencoded_bytes"],
                elf_sha256=elf["elf_sha256"],
                entry=elf["entry"],
                upload_offset=elf["upload_file_offset"],
                upload_bytes=elf["upload_bytes"],
                upload_sha256=elf["upload_sha256"],
                program_types=[p["type"] for p in elf["programs"]],
                sections=[x["name"] for x in elf["sections"]],
                functions=elf["function_count"],
                function_bytes=sum(
                    s["function_bytes"] for s in elf["function_coverage"]
                ),
                symbols=elf["symbol_count"],
                named_entries=elf["named_entries"],
            )
            if child:
                sched = outer["schedule"]
                if sched is None:
                    raise ValueError("HMMS inventory requires a schedule")
                row["schedule"] = dict(
                    counts=sched["counts"],
                    operations=sched["operations"],
                    split_inputs=sched["split_inputs"],
                    split_outputs=sched["split_outputs"],
                    launch=next(
                        i["device"] for i in sched["launches"] if i["child"] == child
                    ),
                    merge_axes=sched["merge_axes"],
                    unreferenced=outer["layout"]["bytes_by_kind"].get(
                        "unreferenced_table", 0
                    ),
                )
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    for item in inventory(p.parse_args().paths):
        print(json.dumps(item, ensure_ascii=False), flush=True)
