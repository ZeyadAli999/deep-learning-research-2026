"""Bounded synthetic CUDA training and fresh-session recovery for TASK 03."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

# Set before importing torch or creating any CUDA context.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .__main__ import _training_fixture, _unlabeled_target
from .checkpoints import load_checkpoint, run_identity
from .inference import create_view_cache, fit_validation_cutoffs, replay
from .model import CifarResNet20
from .provenance import atomic_write, canonical_json, digest, file_digest
from .training import TrainingConfig, fit


CONFIG = TrainingConfig(epochs=2, effective_batch=4, physical_batch=2)
SEED = 17
ATOL = 1e-7
RTOL = 1e-6


def runtime():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA accelerator was not assigned")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(0)
    disk = shutil.disk_usage("/kaggle/working")
    smi = subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader",
    ], text=True).strip()
    return {
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        "torch_cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0), "visible_gpus": torch.cuda.device_count(),
        "vram_free_bytes": free, "vram_total_bytes": total, "nvidia_smi": smi,
        "working_disk_total_bytes": disk.total, "working_disk_free_bytes": disk.free,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "amp": CONFIG.amp, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
    }


def runtime_profile_sha256(hardware):
    """Fingerprint the runtime fields used by both the measured pilot and full training."""
    volatile = {"vram_free_bytes", "working_disk_free_bytes", "working_disk_total_bytes"}
    return digest({key: value for key, value in hardware.items() if key not in volatile})


def compare_states(continued, reference):
    maximum_difference = 0.0

    def compare(actual, expected):
        nonlocal maximum_difference
        if isinstance(expected, torch.Tensor):
            # Deserialization places the reference on CPU. Live optimizer state
            # can stay on CUDA, even when model snapshots were already copied.
            actual = actual.detach().cpu()
            expected = expected.detach().cpu()
            torch.testing.assert_close(actual, expected, atol=ATOL if expected.is_floating_point() else 0,
                                       rtol=RTOL if expected.is_floating_point() else 0)
            if expected.is_floating_point():
                maximum_difference = max(maximum_difference, (actual - expected).abs().max().item())
        elif isinstance(expected, dict):
            if set(actual) != set(expected):
                raise ValueError("State keys differ")
            for key in expected:
                if key != "wall_seconds":
                    compare(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            for a, b in zip(actual, expected, strict=True):
                compare(a, b)
        elif isinstance(expected, float):
            if not np.isclose(actual, expected, atol=ATOL, rtol=RTOL):
                raise ValueError(f"Scalar recovery mismatch: {actual} != {expected}")
        elif actual != expected:
            raise ValueError("Recovery state mismatch")

    for field in ("identity", "config", "runtime", "history", "next_epoch", "inputs_sha256", "stats",
                  "best_epoch", "best_accuracy", "model", "best_model", "optimizer", "scheduler", "scaler", "rng"):
        compare(continued[field], reference[field])
    return {"atol": ATOL, "rtol": RTOL, "max_absolute_tensor_difference": maximum_difference,
            "identical_epoch_order_digests": True, "optimizer_scheduler_rng_checked": True}


def check_inference(state, images, split):
    model = CifarResNet20().to("cuda:0").train()
    model.load_state_dict(state["model"])
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    cutoffs = fit_validation_cutoffs(model, images, split, state["stats"], device="cuda:0", batch_size=4)
    pixels, ids = _unlabeled_target()
    cache = create_view_cache(model, pixels, ids, state["stats"], device="cuda:0", batch_size=24)
    result = replay(cache, cutoffs)
    if model.training or any(not torch.equal(buffers[name], value) for name, value in model.named_buffers()):
        raise ValueError("Inference changed training mode or BatchNorm buffers")
    matched = result.logical_passes[[1, 5, 6, 7]].sum(axis=1).tolist()
    if matched != [360] * 4 or result.actual_cache_forwards != 600:
        raise ValueError("Inference budget mismatch")
    return {"frozen_batchnorm": True, "matched_passes": matched, "actual_cache_forwards": 600}


def execute(source_sha, output, recovery=None):
    started = time.monotonic()
    hardware = runtime()
    print(json.dumps(hardware, sort_keys=True), flush=True)
    torch.cuda.reset_peak_memory_stats()
    images, labels, split = _training_fixture()
    args = dict(seed=SEED, source_sha=source_sha, device="cuda:0")
    identity = run_identity(SEED, asdict(CONFIG), source_sha, split.sha256)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        partial, reference_dir = work / "partial", work / "reference"
        if recovery is None:
            fit(images, labels, split, CONFIG, directory=reference_dir, **args)
            state = fit(images, labels, split, CONFIG, directory=partial, until_epoch=1, **args)
            artifacts.update({
                "start-last.ckpt": partial / "last.ckpt", "start-best.ckpt": partial / "best.ckpt",
                "start-epochs.jsonl": partial / "epochs.jsonl", "reference-last.ckpt": reference_dir / "last.ckpt",
            })
            comparison = None
        else:
            partial.mkdir()
            reference = load_checkpoint(recovery / "reference-last.ckpt", identity)
            initial = load_checkpoint(recovery / "start-last.ckpt", identity)
            if initial["next_epoch"] != 1 or reference["next_epoch"] != 2:
                raise ValueError("Unexpected source checkpoint epochs")
            shutil.copy2(recovery / "start-last.ckpt", partial / "last.ckpt")
            state = fit(images, labels, split, CONFIG, directory=partial, resume=True, **args)
            comparison = compare_states(state, reference)
            artifacts.update({
                "resumed-last.ckpt": partial / "last.ckpt", "resumed-best.ckpt": partial / "best.ckpt",
                "resumed-epochs.jsonl": partial / "epochs.jsonl",
            })
        inference = check_inference(state, images, split)
        if not all(np.isfinite(row["train_loss"]) for row in state["history"]):
            raise ValueError("Nonfinite training trajectory")
        torch.cuda.synchronize()
        write_started = time.monotonic()
        for name, path in artifacts.items():
            shutil.copy2(path, output / name)
        result = {
            "source_sha": source_sha, "runtime": hardware, "stage": "resume" if recovery else "start",
            "finite_cuda_training": True, "inference": inference, "comparison": comparison,
            "history": state["history"], "elapsed_seconds": time.monotonic() - started,
            "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
            "artifact_sha256": {name: file_digest(output / name) for name in artifacts},
            "local_copy_and_hash_seconds": time.monotonic() - write_started,
        }
        atomic_write(output / "evidence.json", canonical_json(result) + b"\n")
    print(f"Synthetic {result['stage']} passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recovery", type=Path)
    args = parser.parse_args()
    execute(args.source_sha, args.output, args.recovery)


if __name__ == "__main__":
    main()
