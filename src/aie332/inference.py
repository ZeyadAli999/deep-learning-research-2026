"""Label-free validation threshold fitting, five-view caches and policy replay."""

import io
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

from .data import ordered_ids, source_assignments, source_image
from .provenance import atomic_write, canonical_json, file_digest
from .training import normalized

CHUNK_SIZE = 120
POLICIES = ("identity", "fixed_three", "fixed_five", "clean_cutoff", "noise_cutoff", "entropy_rank",
            "random", "random_complement")


def views(images):
    padded = np.pad(images, ((0, 0), (2, 2), (2, 2), (0, 0)), mode="reflect")
    return (images, images[:, :, ::-1], padded[:, 2:34, 4:36], padded[:, 2:34, :32], padded[:, 4:36, 2:34])


def entropy(probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float32)
    terms = np.zeros_like(probabilities)
    np.log(probabilities, out=terms, where=probabilities > 0)
    return -(probabilities * terms).sum(axis=-1)


@dataclass(frozen=True)
class Cutoffs:
    clean: float
    noise: float
    clean_validation_rate: float
    noise_validation_rate: float


@dataclass(frozen=True)
class ViewCache:
    ids: np.ndarray
    probabilities: np.ndarray
    actual_forwards: int


@torch.inference_mode()
def _probabilities(model, images, stats, device):
    model.eval()
    result = model(normalized(images, stats, device)).float().softmax(1)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite inference probabilities")
    return result.cpu().numpy()


def fit_validation_cutoffs(model, training_images, split, stats, *, device="cpu", batch_size=128):
    ids = split.validation
    if sorted(split.train + ids) != list(range(len(training_images))):
        raise ValueError("Threshold fitting requires a complete train/validation partition")
    assignments = source_assignments(ids)
    clean_scores, noise_scores = [], []
    for start in range(0, len(ids), batch_size):
        group = list(ids[start:start + batch_size])
        clean = training_images[group]
        noise = np.stack([source_image(pixels, i, assignments[i]) for i, pixels in zip(group, clean, strict=True)])
        clean_scores.extend(entropy(_probabilities(model, clean, stats, device)))
        noise_scores.extend(entropy(_probabilities(model, noise, stats, device)))
    return cutoffs_from_scores(clean_scores, noise_scores)


def cutoffs_from_scores(clean_scores, noise_scores):
    clean, noise = np.asarray(clean_scores, dtype=np.float64), np.asarray(noise_scores, dtype=np.float64)
    if (clean.ndim != 1 or clean.shape != noise.shape or not len(clean)
            or not np.isfinite(clean).all() or not np.isfinite(noise).all()):
        raise ValueError("Cutoffs require finite, paired validation scores")
    clean_cutoff, noise_cutoff = float(np.median(clean)), float(np.median(noise))
    return Cutoffs(clean_cutoff, noise_cutoff, float(np.mean(clean > clean_cutoff)),
                   float(np.mean(noise > noise_cutoff)))


def _validate_ids(ids):
    ids = np.asarray(ids)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or len(np.unique(ids)) != len(ids)):
        raise ValueError("Expected nonempty unique integer original IDs")
    return ids


def create_view_cache(model, images, ids, stats, *, device="cpu", batch_size=128):
    ids = _validate_ids(ids)
    if images.shape != (len(ids), 32, 32, 3) or images.dtype != np.uint8 or batch_size < 1:
        raise ValueError("Expected one uint8 32x32 RGB image per ID and a positive batch size")
    probabilities = np.empty((len(ids), 5, 10), np.float32)
    actual_forwards = 0
    for start in range(0, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        for view, pixels in enumerate(views(images[start:end])):
            probabilities[start:end, view] = _probabilities(model, pixels, stats, device)
            actual_forwards += len(pixels)
    return ViewCache(ids.copy(), probabilities, actual_forwards)


def matched_masks(ids, scores):
    ids = _validate_ids(ids)
    scores = np.asarray(scores)
    if len(ids) != CHUNK_SIZE or scores.shape != ids.shape or not np.isfinite(scores).all():
        raise ValueError("Matched budgets require 120 IDs and finite scores")
    rank = np.zeros(CHUNK_SIZE, dtype=bool)
    rank[np.lexsort((ids, -scores))[:CHUNK_SIZE // 2]] = True
    random_ids = ordered_ids(ids, "random")[:CHUNK_SIZE // 2]
    random = np.isin(ids, random_ids)
    return rank, random, ~random


@dataclass(frozen=True)
class Predictions:
    ids: np.ndarray
    predictions: np.ndarray
    logical_passes: np.ndarray
    selected: np.ndarray
    entropy: np.ndarray
    actual_cache_forwards: int


def replay(cache, cutoffs):
    ids = _validate_ids(cache.ids)
    p = cache.probabilities
    if (len(ids) % CHUNK_SIZE or p.shape != (len(ids), 5, 10)
            or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=2), 1)
            or cache.actual_forwards != len(ids) * 5):
        raise ValueError("Expected a complete finite five-view cache")
    scores = entropy(p[:, 0])
    ranked = np.concatenate([
        np.stack(matched_masks(ids[start:start + CHUNK_SIZE], scores[start:start + CHUNK_SIZE]))
        for start in range(0, len(ids), CHUNK_SIZE)
    ], axis=1)
    selected = np.vstack([
        np.zeros(len(ids), dtype=bool),
        np.ones((2, len(ids)), dtype=bool),
        scores.astype(np.float64) > cutoffs.clean,
        scores.astype(np.float64) > cutoffs.noise,
        ranked,
    ])
    passes = 1 + 4 * selected.astype(np.int16)
    passes[1] = 3
    one = p[:, 0].argmax(axis=1)
    five = p.mean(axis=1).argmax(axis=1)
    predictions = np.where(selected, five, one)
    predictions[1] = p[:, :3].mean(axis=1).argmax(axis=1)
    return Predictions(ids, predictions, passes, selected, scores, cache.actual_forwards)


def seal_predictions(path, result):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **{field.name: getattr(result, field.name) for field in fields(Predictions)})
    atomic_write(path, buffer.getvalue())
    sha256 = file_digest(path)
    atomic_write(Path(path).with_suffix(".sha256"), canonical_json({"sha256": sha256}) + b"\n")
    return sha256


def load_sealed(path, expected_sha256):
    if file_digest(path) != expected_sha256:
        raise ValueError("Prediction artifact digest mismatch")
    with np.load(path, allow_pickle=False) as artifact:
        if set(artifact.files) != {field.name for field in fields(Predictions)}:
            raise ValueError("Unexpected prediction artifact schema")
        values = {name: artifact[name] for name in artifact.files}
    values["actual_cache_forwards"] = int(values["actual_cache_forwards"])
    return Predictions(**values)
