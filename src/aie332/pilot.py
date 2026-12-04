"""Pending-review launcher for a bounded Kaggle train/validation pilot."""

import argparse
import hmac
import json
import re
import shutil
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data import source_assignments, source_image, training_split
from .checkpoints import load_checkpoint, run_identity
from .inference import CHUNK_SIZE, create_view_cache
from .model import CifarResNet20
from .preflight import compare_states, runtime
from .provenance import atomic_write, canonical_json, digest, file_digest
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


def stage_recovery(directory, proof_digest, output, identity, input_manifest_sha, runtime_profile_sha):
    proof_path, checkpoint = directory / "pilot-evidence.json", directory / "last.ckpt"
    if directory.resolve() == output.resolve() or (output / "last.ckpt").exists():
        raise ValueError("Recovery requires a fresh output directory")
    if not hmac.compare_digest(file_digest(proof_path), proof_digest):
        raise ValueError("Recovery evidence digest mismatch")
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    if (proof.get("purpose") != "train-validation pilot only" or proof.get("stage") != "start"
            or proof.get("input_manifest_sha256") != input_manifest_sha or proof.get("identity") != identity):
        raise ValueError("Recovery evidence does not match this pilot")
    if proof.get("runtime_profile_sha256") != runtime_profile_sha:
        raise ValueError("Recovery runtime profile does not match the start stage")
    if not hmac.compare_digest(file_digest(checkpoint), proof["artifacts_sha256"]["last.ckpt"]):
        raise ValueError("Recovery checkpoint digest mismatch")
    if load_checkpoint(checkpoint, identity)["next_epoch"] != 1:
        raise ValueError("Recovery expected an epoch-one checkpoint")
    atomic_write(output / "last.ckpt", checkpoint.read_bytes())


def run_training(images, labels, split, config, *, source_sha, output, device, input_manifest_sha, runtime_profile_sha,
                 recovery=None, proof_digest=None):
    """One pilot epoch, or one resumed epoch plus its two-epoch uninterrupted reference."""
    identity = run_identity(17, asdict(config), source_sha, split.sha256)
    options = dict(seed=17, source_sha=source_sha, device=device)
    timings = []
    if recovery is None:
        state = fit(images, labels, split, config, directory=output, until_epoch=1,
                    stage_timings=timings, **options)
        return state, {"start": timings}, None, None
    started = time.monotonic()
    stage_recovery(recovery, proof_digest, output, identity, input_manifest_sha, runtime_profile_sha)
    reattachment_seconds = time.monotonic() - started
    state = fit(images, labels, split, config, directory=output, until_epoch=2, resume=True,
                stage_timings=timings, **options)
    reference_timings = []
    with tempfile.TemporaryDirectory() as reference_dir:
        reference = fit(images, labels, split, config, directory=Path(reference_dir), until_epoch=2,
                        stage_timings=reference_timings, **options)
    comparison = compare_states(state, reference)
    return state, {"continuation": timings, "uninterrupted_reference": reference_timings}, comparison, reattachment_seconds


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-bundle", type=Path, required=True)
    parser.add_argument("--approved-manifest-sha256", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-batch", type=int, choices=(128, 64, 32, 16), default=128)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--recovery-input", type=Path)
    parser.add_argument("--recovery-proof-sha256")
    args = parser.parse_args(argv)
    if (not re.fullmatch(r"[0-9a-f]{64}", args.approved_manifest_sha256)
            or not re.fullmatch(r"[0-9a-f]{40}", args.source_sha)):
        parser.error("Full approved manifest digest and source commit are required")
    if (args.recovery_input is None) != (args.recovery_proof_sha256 is None):
        parser.error("Recovery input and proof digest must be supplied together")
    if args.recovery_proof_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", args.recovery_proof_sha256):
        parser.error("Recovery requires a full lowercase evidence digest")
    return args


def main():
    args = parse_args()
    if not Path("/kaggle/working").is_dir() or not args.output.resolve().is_relative_to("/kaggle/working"):
        raise SystemExit("Pilot output must be under the Kaggle working directory")
    started = time.monotonic()
    hardware = runtime()
    images, labels, split = load_pilot_inputs(args.train_bundle, args.approved_manifest_sha256)
    staging_seconds = time.monotonic() - started
    config = TrainingConfig(physical_batch=args.physical_batch, amp=args.amp)
    hardware["amp"] = config.amp
    volatile = {"vram_free_bytes", "working_disk_free_bytes", "working_disk_total_bytes"}
    runtime_profile_sha = digest({key: value for key, value in hardware.items() if key not in volatile})
    torch.cuda.reset_peak_memory_stats()
    training_started = time.monotonic()
    state, stage_timings, comparison, recovery_seconds = run_training(
        images, labels, split, config, source_sha=args.source_sha, output=args.output, device="cuda:0",
        input_manifest_sha=args.approved_manifest_sha256, recovery=args.recovery_input,
        proof_digest=args.recovery_proof_sha256, runtime_profile_sha=runtime_profile_sha,
    )
    training_workflow_seconds = time.monotonic() - training_started
    cache_seconds = []
    preparation_seconds, cache_forwards = None, None
    if args.recovery_input is None:
        begun = time.monotonic()
        model = CifarResNet20().to("cuda:0")
        model.load_state_dict(state["best_model"])
        assignments = source_assignments(split.validation)
        ids = split.validation[:2 * CHUNK_SIZE]
        pixels = np.stack([source_image(images[i], i, assignments[i]) for i in ids])
        torch.cuda.synchronize()
        preparation_seconds = time.monotonic() - begun
        for _ in range(2):
            begun = time.monotonic()
            cache = create_view_cache(model, pixels, ids, state["stats"], device="cuda:0",
                                      batch_size=args.physical_batch)
            torch.cuda.synchronize()
            cache_seconds.append(time.monotonic() - begun)
        cache_forwards = cache.actual_forwards
    digest_started = time.monotonic()
    artifact_hashes = {name: file_digest(args.output / name) for name in ("last.ckpt", "best.ckpt", "epochs.jsonl")}
    free_end, total_memory = torch.cuda.mem_get_info(0)
    evidence = {
        "purpose": "train-validation pilot only", "runtime": hardware, "history": state["history"],
        "stage": "resume" if args.recovery_input else "start", "identity": state["identity"],
        "input_manifest_sha256": args.approved_manifest_sha256, "artifacts_sha256": artifact_hashes,
        "runtime_profile_sha256": runtime_profile_sha,
        "stage_timings": stage_timings, "comparison": comparison, "recovery_staging_seconds": recovery_seconds,
        "training_workflow_seconds": training_workflow_seconds, "artifact_digest_seconds": time.monotonic() - digest_started,
        "staging_seconds": staging_seconds, "validation_cache_seconds": cache_seconds,
        "source_preparation_seconds": preparation_seconds, "forwards_per_cache": cache_forwards,
        "end_free_vram_bytes": free_end, "total_vram_bytes": total_memory,
        "working_disk_free_bytes_at_end": shutil.disk_usage(args.output).free,
        "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
    }
    atomic_write(args.output / "pilot-evidence.json", canonical_json(evidence) + b"\n")


if __name__ == "__main__":
    main()
