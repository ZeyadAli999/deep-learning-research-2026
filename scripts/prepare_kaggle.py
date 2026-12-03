"""Stage a commit-pinned source bundle and a private, CPU-only setup notebook locally."""

import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATHS = ("src/aie332", "configs/protocol.json", "requirements.txt")
SLUG = r"[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*"


def git(*arguments):
    return subprocess.check_output(["git", "-C", str(ROOT), *arguments])


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare(commit, output, kernel, source_dataset):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Supply an exact full lowercase commit ID")
    if not all(re.fullmatch(SLUG, slug) for slug in (kernel, source_dataset)):
        raise ValueError("Kaggle input and notebook IDs must be owner/slug")
    if git("rev-parse", f"{commit}^{{commit}}").decode().strip() != commit:
        raise ValueError("Source must identify a commit")
    listing = git("ls-tree", "-r", "-z", commit, "--", *SOURCE_PATHS).decode().split("\0")
    files = {}
    for row in filter(None, listing):
        entry, name = row.split("\t", 1)
        mode, kind, blob = entry.split(" ")
        if mode not in ("100644", "100755") or kind != "blob":
            raise ValueError(f"Expecting a regular source file: {name}")
        if name in SOURCE_PATHS[1:] or re.fullmatch(r"src/aie332/[a-z_][a-z_0-9]*\.py", name):
            files[name] = git("cat-file", "blob", blob)
    if not set(SOURCE_PATHS[1:]).issubset(files) or "src/aie332/__main__.py" not in files:
        raise ValueError("Implementation, configuration and dependency lock must exist in commit")

    output.mkdir(parents=True, exist_ok=False)
    source_dir, notebook_dir = output / "source", output / "notebook"
    source_dir.mkdir()
    notebook_dir.mkdir()
    source_zip = source_dir / "source.zip"
    with zipfile.ZipFile(source_zip, "x") as bundled:
        for name, content in sorted(files.items()):
            bundled.writestr(zipfile.ZipInfo(name), content)
    manifest = {
        "source_sha": commit,
        "bundle_sha256": hashlib.sha256(source_zip.read_bytes()).hexdigest(),
        "files": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
    }
    dump(source_dir / "manifest.json", manifest)
    dump(notebook_dir / "kernel-metadata.json", {
        "id": kernel, "title": "AIE332 Private Setup", "code_file": "setup.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_internet": False, "dataset_sources": [source_dataset],
    })
    cell = f"""from pathlib import Path
import hashlib
import zipfile

# This setup notebook verifies only source provenance. It runs no experiment.
candidates = list(Path('/kaggle/input').rglob('source.zip'))
if len(candidates) != 1:
    raise ValueError('Attach exactly one approved, pinned source bundle')
bundle = candidates[0].read_bytes()
if hashlib.sha256(bundle).hexdigest() != {manifest['bundle_sha256']!r}:
    raise ValueError('Source bundle digest mismatch')
with zipfile.ZipFile(candidates[0]) as source:
    for path, expected in {manifest['files']!r}.items():
        if hashlib.sha256(source.read(path)).hexdigest() != expected:
            raise ValueError(f'Source digest mismatch: {{path}}')
print('Verified source commit', {commit!r})
"""
    dump(notebook_dir / "setup.ipynb", {
        "nbformat": 4, "nbformat_minor": 5, "metadata": {},
        "cells": [{"id": "verify-source", "cell_type": "code", "metadata": {},
                   "source": cell.splitlines(keepends=True), "outputs": [], "execution_count": None}],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--source-dataset", required=True)
    args = parser.parse_args()
    prepare(args.commit, args.output, args.kernel, args.source_dataset)


if __name__ == "__main__":
    main()
