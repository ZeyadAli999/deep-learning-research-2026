"""Epoch-boundary state with integrity and provenance validation."""

import hashlib
import hmac
import io
import random
from pathlib import Path

import numpy as np
import torch

from .provenance import atomic_write, canonical_json, digest

_MAGIC = b"AIE332-1\n"


def run_identity(seed, config, source_sha, split_sha):
    return {
        "seed": seed,
        "config_sha256": digest(config),
        "source_sha": source_sha,
        "split_sha256": split_sha,
    }


def save_checkpoint(path, state):
    payload = io.BytesIO()
    torch.save(state, payload)
    body = payload.getvalue()
    atomic_write(path, _MAGIC + hashlib.sha256(body).digest() + body)


def load_checkpoint(path, identity):
    content = Path(path).read_bytes()
    header = len(_MAGIC)
    checksum, body = content[header:header + 32], content[header + 32:]
    if not content.startswith(_MAGIC) or not body or not hmac.compare_digest(
        hashlib.sha256(body).digest(), checksum,
    ):
        raise ValueError("Checkpoint integrity check failed")
    state = torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)
    if state.get("identity") != identity:
        raise ValueError("Checkpoint provenance mismatch")
    return state


def capture_rng(device):
    algorithm, values, position, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, values.tolist(), position, has_gauss, cached_gauss),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    algorithm, values, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((algorithm, np.asarray(values, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def write_run_artifacts(directory, state):
    """Commit last first. Best and logs can always be rebuilt from verified last."""
    directory = Path(directory)
    save_checkpoint(directory / "last.ckpt", state)
    materialize_derived(directory, state)


def materialize_derived(directory, state):
    directory = Path(directory)
    history = state["history"]
    if [row["epoch"] for row in history] != list(range(state["next_epoch"])):
        raise ValueError("Checkpoint history must contain one row per completed epoch")
    save_checkpoint(directory / "best.ckpt", {
        "identity": state["identity"],
        "config": state["config"],
        "epoch": state["best_epoch"],
        "accuracy": state["best_accuracy"],
        "model": state["best_model"],
    })
    atomic_write(directory / "epochs.jsonl", b"".join(canonical_json(row) + b"\n" for row in history))
