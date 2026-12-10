"""Build the approved ShiftLab snapshot from exact Git blobs."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "0ada5c2d14ad0813ea61f92aa0d7788be605ffe0"
TRUSTED_SHA = "948be7d4de9ea9858fe29f0a3eace05d0249eef9437063cfae3b7848eef6af15"


def blob(ref):
    return subprocess.check_output(["git", "show", ref], cwd=ROOT)


def verified(payload, digest):
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Official release bytes differ from the independently reviewed digest")
    return payload


def main():
    manifest_bytes = verified(blob(f"{MANIFEST}:docs/v2/evidence/task15/reviewed-aggregate-manifest.json"),
                              TRUSTED_SHA)
    manifest = json.loads(manifest_bytes)
    with TemporaryDirectory(prefix="shiftlab-review-") as output:
        directory = Path(output)
        review = directory / "manifest.json"
        review.write_bytes(manifest_bytes)
        for name, digest in sorted(manifest["release_files"].items()):
            data = blob(f"{manifest['source_commit']}:{manifest['source_path']}/{name}")
            (directory / name).write_bytes(verified(data, digest))
        print(f"Independent manifest pin and {len(manifest['release_files'])} release file digests verified.",
              flush=True)
        subprocess.run([sys.executable, str(Path(__file__).with_name("build_data.py")),
                        "--v2-aggregates", output, "--reviewed-manifest", str(review),
                        "--trusted-manifest-sha256", TRUSTED_SHA], check=True)


if __name__ == "__main__":
    main()
