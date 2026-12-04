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
DATASET = rf"{SLUG}(?:/[1-9][0-9]*)?"


def git(*arguments):
    return subprocess.check_output(["git", "-C", str(ROOT), *arguments])


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare(commit, output, kernel, source_dataset, *, preflight=False, recovery_dataset=None, recovery_proof=None):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Supply an exact full lowercase commit ID")
    if not re.fullmatch(SLUG, kernel) or not re.fullmatch(DATASET, source_dataset):
        raise ValueError("Kaggle notebook needs owner/slug and dataset accepts an optional /version")
    if (recovery_dataset is None) != (recovery_proof is None):
        raise ValueError("Recovery dataset and proof must be supplied together")
    recovery_files = {}
    if recovery_dataset:
        if not preflight or not re.fullmatch(DATASET, recovery_dataset):
            raise ValueError("Recovery inputs require preflight mode and a private dataset slug")
        proof = json.loads(recovery_proof.read_text(encoding="utf-8"))
        if proof["source_sha"] != commit or proof["stage"] != "start":
            raise ValueError("Recovery proof does not describe the first session for this commit")
        recovery_files = {name: proof["artifact_sha256"][name]
                          for name in ("start-last.ckpt", "reference-last.ckpt")}
        if any(not re.fullmatch(r"[0-9a-f]{64}", sha) for sha in recovery_files.values()):
            raise ValueError("Invalid recovery digest")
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
    manifest_digest = hashlib.sha256((source_dir / "manifest.json").read_bytes()).hexdigest()
    dataset_sources = [source_dataset]
    if recovery_dataset:
        dataset_sources.append(recovery_dataset)
    dump(notebook_dir / "kernel-metadata.json", {
        "id": kernel, "title": kernel.split("/")[1].replace("-", " "), "code_file": "setup.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": preflight, "enable_internet": False, "dataset_sources": dataset_sources,
    })
    cell = f"""from pathlib import Path
import hashlib
import zipfile

expected_files = {manifest['files']!r}
attached = [path for path in Path('/kaggle/input').rglob('manifest.json')
            if hashlib.sha256(path.read_bytes()).hexdigest() == {manifest_digest!r}]
if len(attached) != 1:
    raise ValueError('Attach exactly one source input with the pinned manifest digest')
source_root = attached[0].parent
bundle = source_root / 'source.zip'
if bundle.is_file():
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != {manifest['bundle_sha256']!r}:
        raise ValueError('Source bundle digest mismatch')
    with zipfile.ZipFile(bundle) as archive:
        payloads = {{name: archive.read(name) for name in expected_files}}
else:
    # Kaggle can unpack uploaded archives into a same-stem directory.
    payloads = {{name: (source_root / 'source' / name).read_bytes() for name in expected_files}}
for name, expected in expected_files.items():
    if hashlib.sha256(payloads[name]).hexdigest() != expected:
        raise ValueError(f'Source digest mismatch: {{name}}')
print('Verified source commit', {commit!r})
"""
    if preflight:
        cell += f"""
import os
import subprocess
import sys
import tempfile

expected_recovery = {recovery_files!r}
recovery = None
for name, expected in expected_recovery.items():
    attachments = list(Path('/kaggle/input').rglob(name))
    if len(attachments) != 1 or hashlib.sha256(attachments[0].read_bytes()).hexdigest() != expected:
        raise ValueError(f'Recovery artifact absent or digest mismatch: {{name}}')
    if recovery is not None and recovery != attachments[0].parent:
        raise ValueError('Recovery inputs must come from one attached generation')
    recovery = attachments[0].parent
with tempfile.TemporaryDirectory() as directory:
    for name, payload in payloads.items():
        target = Path(directory) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    environment = dict(os.environ, PYTHONPATH=str(Path(directory) / 'src'),
                       CUBLAS_WORKSPACE_CONFIG=':4096:8')
    command = [sys.executable, '-m', 'aie332.preflight', '--source-sha', {commit!r},
               '--output', '/kaggle/working']
    if recovery:
        command.extend(['--recovery', str(recovery)])
    subprocess.run(command, env=environment, timeout=180, check=True)
"""
    dump(notebook_dir / "setup.ipynb", {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
        "cells": [{"id": "verify-source", "cell_type": "code", "metadata": {},
                   "source": cell.splitlines(keepends=True), "outputs": [], "execution_count": None}],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--source-dataset", required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--recovery-dataset")
    parser.add_argument("--recovery-proof", type=Path)
    args = parser.parse_args()
    prepare(args.commit, args.output, args.kernel, args.source_dataset, preflight=args.preflight,
            recovery_dataset=args.recovery_dataset, recovery_proof=args.recovery_proof)


if __name__ == "__main__":
    main()
