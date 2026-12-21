#!/usr/bin/env python3
"""Fail when assistant instruction files are tracked or packaged.

Local instruction files belong in .git/info/exclude, which is not tracked.

Usage:
  scripts/check_instruction_files.py           check `git ls-files`
  check_instruction_files.py --package       check `cargo package --list` for every workspace crate
  check_instruction_files.py --package --manifest-path PATH   check one manifest's crates
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"agents.md", "claude.md", "gemini.md", ".cursorrules", "copilot-instructions.md"}
DIRECTORIES = {".claude", ".cursor", ".codex"}


def flagged(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return bool(parts) and (parts[-1].lower() in NAMES or any(part in DIRECTORIES for part in parts[:-1]))


def tracked(root: Path) -> list[str]:
    output = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True,
                            capture_output=True).stdout.decode()
    return [path for path in output.split("\0") if path]


def packaged(manifest: Path) -> dict[str, list[str]]:
    metadata = json.loads(subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", str(manifest)],
        check=True, capture_output=True, text=True).stdout)
    lists = {}
    for package in metadata["packages"]:
        if package.get("publish") == []:
            continue
        output = subprocess.run(
            ["cargo", "package", "--list", "--allow-dirty", "--manifest-path", str(manifest),
             "-p", package["name"]],
            check=True, capture_output=True, text=True).stdout
        lists[package["name"]] = output.splitlines()
    return lists


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", action="store_true", help="check packaged file lists")
    parser.add_argument("--manifest-path", type=Path, default=ROOT / "Cargo.toml")
    args = parser.parse_args()
    found = []
    if args.package:
        for name, files in packaged(args.manifest_path).items():
            found += [f"{name}: {path}" for path in files if flagged(path)]
    else:
        found = [path for path in tracked(args.manifest_path.parent) if flagged(path)]
    for item in found:
        print(f"instruction file: {item}", file=sys.stderr)
    if found:
        print("Remove these files; keep local instruction files in .git/info/exclude.", file=sys.stderr)
        return 1
    print("no instruction files " + ("packaged" if args.package else "tracked"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
