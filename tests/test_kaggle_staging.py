import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest


def test_staged_verifier_accepts_provider_unpacked_layout_and_rejects_drift(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    stage, mount = tmp_path / "staged", tmp_path / "mount"
    subprocess.run([
        sys.executable, str(root / "scripts/prepare_kaggle.py"), "--commit", source, "--output", str(stage),
        "--kernel", "example/test-setup", "--source-dataset", "example/private-source/1",
    ], cwd=root, check=True)
    mount.mkdir()
    notebook = json.loads((stage / "notebook/setup.ipynb").read_text(encoding="utf-8"))
    metadata = json.loads((stage / "notebook/kernel-metadata.json").read_text(encoding="utf-8"))
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    assert metadata["is_private"] and not metadata["enable_internet"] and not metadata["enable_gpu"]
    assert metadata["dataset_sources"] == ["example/private-source/1"]
    cell = "".join(notebook["cells"][0]["source"]).replace("'/kaggle/input'", repr(str(mount)))
    shutil.copy2(stage / "source/manifest.json", mount)
    shutil.copy2(stage / "source/source.zip", mount)
    exec(compile(cell, "<zip mount verifier>", "exec"), {})
    with zipfile.ZipFile(mount / "source.zip") as zipped:
        zipped.extractall(mount / "source")
    (mount / "source.zip").unlink()
    exec(compile(cell, "<unpacked mount verifier>", "exec"), {})
    with (mount / "source/requirements.txt").open("ab") as stream:
        stream.write(b"drift")
    with pytest.raises(ValueError, match="Source digest mismatch"):
        exec(compile(cell, "<changed mount verifier>", "exec"), {})
