"""Pending-review launcher for a single authorized Kaggle train/validation pilot."""

import argparse
import hmac
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from .data import source_assignments, source_image, training_split
from .inference import CHUNK_SIZE, create_view_cache
from .model import CifarResNet20
from .preflight import runtime
from .provenance import atomic_write, canonical_json, file_digest
from .training import TrainingConfig, fit


def official_training_manifest(labels):
    labels = np.asarray(labels)
    if (labels.shape != (50000,) or labels.dtype.kind not in "iu"
            or np.any((labels < 0) | (labels >= 10)) or not np.all(np.bincount(labels.astype(int)) == 5000)
            or len(np.unique(labels)) != 10):
        raise ValueError("Expected the full 50,000 training labels, balanced over ten classes")
    return training_split(labels, validation_per_class=500)


def load_pilot_inputs(directory, approved_digest):
    """Load only the steward-prepared training bundle with an independently approved digest."""
    names = {"pilot-input.json", "train-images.npy", "train-labels.npy"}
    if {path.name for path in directory.iterdir()} != names:
        raise ValueError("Pilot bundle must contain exactly the training arrays and manifest")
    if any(not (directory / name).is_file() or (directory / name).is_symlink() for name in names):
        raise ValueError("Pilot bundle entries must be regular files")
    manifest = directory / "pilot-input.json"
    if not hmac.compare_digest(file_digest(manifest), approved_digest):
        raise ValueError("Pilot bundle manifest is not the approved digest")
    approval = json.loads(manifest.read_text(encoding="utf-8"))
    if (approval.get("scope") != "official-cifar10-training-partition-only"
            or not approval.get("approval_reference")
            or set(approval.get("sha256", {})) != names - {"pilot-input.json"}):
        raise ValueError("Expected an approved train-only manifest")
    for name, sha in approval["sha256"].items():
        if not hmac.compare_digest(file_digest(directory / name), sha):
            raise ValueError(f"Digest mismatch: {name}")
    images = np.load(directory / "train-images.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(directory / "train-labels.npy", mmap_mode="r", allow_pickle=False)
    if images.shape != (50000, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Expected the original training image order and shape")
    split = official_training_manifest(labels)
    if split.sha256 != approval.get("split_sha256"):
        raise ValueError("Stratified split does not match the approved manifest")
    return images, labels, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-bundle", type=Path, required=True)
    parser.add_argument("--approved-manifest-sha256", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-batch", type=int, choices=(128, 64, 32, 16), default=128)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    if (not re.fullmatch(r"[0-9a-f]{64}", args.approved_manifest_sha256)
            or not re.fullmatch(r"[0-9a-f]{40}", args.source_sha)):
        parser.error("Full approved manifest digest and source commit are required")
    if not Path("/kaggle/working").is_dir() or not args.output.resolve().is_relative_to("/kaggle/working"):
        parser.error("Pilot output must be under the Kaggle working directory")
    started = time.monotonic()
    hardware = runtime()
    images, labels, split = load_pilot_inputs(args.train_bundle, args.approved_manifest_sha256)
    staging_seconds = time.monotonic() - started
    config = TrainingConfig(physical_batch=args.physical_batch, amp=args.amp)
    hardware["amp"] = config.amp
    torch.cuda.reset_peak_memory_stats()
    state = fit(images, labels, split, config, seed=17, source_sha=args.source_sha,
                directory=args.output, device="cuda:0", until_epoch=1)
    model = CifarResNet20().to("cuda:0")
    model.load_state_dict(state["best_model"])
    assignments = source_assignments(split.validation)
    ids = split.validation[:2 * CHUNK_SIZE]
    pixels = np.stack([source_image(images[i], i, assignments[i]) for i in ids])
    cache_seconds = []
    for _ in range(2):
        torch.cuda.synchronize()
        begun = time.monotonic()
        cache = create_view_cache(model, pixels, ids, state["stats"], device="cuda:0",
                                  batch_size=args.physical_batch)
        torch.cuda.synchronize()
        cache_seconds.append(time.monotonic() - begun)
    evidence = {
        "purpose": "train-validation pilot only", "runtime": hardware, "history": state["history"],
        "staging_seconds": staging_seconds, "validation_cache_seconds": cache_seconds,
        "forwards_per_cache": cache.actual_forwards,
        "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
    }
    atomic_write(args.output / "pilot-evidence.json", canonical_json(evidence) + b"\n")


if __name__ == "__main__":
    main()
