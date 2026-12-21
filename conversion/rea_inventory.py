"""Summarize complete REA inspect-elf-dependencies JSON reports without absolute paths."""

import argparse
import json
from pathlib import Path, PureWindowsPath


def inventory(directory):
    entries = {}
    for path in sorted(directory.glob("*.elf.json")):
        report = json.loads(path.read_bytes())
        result = report["normalized_result"]
        if (
            report["operation"] != "inspect_elf_dependencies"
            or result["coverage"]["status"] != "complete"
            or result["issues"]
        ):
            raise ValueError(f"Incomplete ELF inspection in {path.name}")
        artifact = result["artifact"]
        source = PureWindowsPath(artifact["path"])
        key = f"{source.parent.name}/{source.name}"
        if (
            key in entries
            or not source.parent.name
            or source.name != report["subject"]["name"]
        ):
            raise ValueError(f"Ambiguous artifact name in {path.name}")
        entries[key] = {
            "architecture": result["architecture"],
            "bytes": artifact["bytes"],
            "sha256": artifact["sha256"],
            "needed": [dep["name"] for dep in result["needed"]],
        }
    if not entries:
        raise ValueError("No *.elf.json reports found")
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.directory), indent=2, sort_keys=True))
