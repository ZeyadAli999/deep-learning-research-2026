"""Reproducible CPU entry points. This CLI accepts only internally generated fixtures."""

import argparse
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .checkpoints import load_checkpoint, run_identity
from .data import training_split
from .inference import CHUNK_SIZE, create_view_cache, fit_validation_cutoffs, load_sealed, replay, seal_predictions
from .model import CifarResNet20
from .provenance import atomic_write, canonical_json, file_digest
from .scoring import policy_metrics
from .training import TrainingConfig, fit

_PROTOCOL_PATH = Path(__file__).resolve().parents[2] / "configs" / "protocol.json"


def _training_fixture():
    rng = np.random.default_rng(42)
    images = rng.integers(0, 256, (12, 32, 32, 3), dtype=np.uint8)
    labels = np.arange(12) % 4
    return images, labels, training_split(labels, 1)


def _unlabeled_target():
    rng = np.random.default_rng(777)
    pixels = rng.integers(0, 256, (CHUNK_SIZE, 32, 32, 3), dtype=np.uint8)
    return pixels, np.arange(CHUNK_SIZE)


def _train(args):
    images, labels, split = _training_fixture()
    fit(images, labels, split, args.config, seed=args.seed, source_sha=args.source_sha,
        directory=args.directory, device="cpu", until_epoch=args.until_epoch, resume=args.resume)


def _infer(args):
    images, _, split = _training_fixture()
    identity = run_identity(args.seed, asdict(args.config), args.source_sha, split.sha256)
    best_path = args.directory / "best.ckpt"
    last = load_checkpoint(args.directory / "last.ckpt", identity)
    if last["next_epoch"] != args.config.epochs:
        raise ValueError("Complete the synthetic fixture epochs before inference")
    best = load_checkpoint(best_path, identity)
    if best["epoch"] != last["best_epoch"] or any(
        not torch.equal(value, last["best_model"][name]) for name, value in best["model"].items()
    ):
        raise ValueError("Best artifact disagrees with the authoritative last checkpoint")
    model = CifarResNet20()
    model.load_state_dict(best["model"])
    cutoffs = fit_validation_cutoffs(model, images, split, last["stats"], batch_size=4)
    target, original_ids = _unlabeled_target()
    predictions = replay(create_view_cache(model, target, original_ids, last["stats"], batch_size=24), cutoffs)
    sha256 = seal_predictions(args.directory / "unscored.npz", predictions)
    metadata = {"synthetic": True, "source_sha": args.source_sha, "seed": args.seed,
                "predictions_sha256": sha256, "checkpoint_sha256": file_digest(best_path),
                "thresholds": asdict(cutoffs)}
    atomic_write(args.directory / "unscored-manifest.json", canonical_json(metadata) + b"\n")
    print(sha256)


def _score(args):
    manifest = json.loads((args.directory / "unscored-manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("synthetic") is not True or manifest["source_sha"] != args.source_sha
            or manifest["seed"] != args.seed or manifest["predictions_sha256"] != args.predictions_sha):
        raise ValueError("Steward scoring requires the expected synthetic prediction digest and manifest")
    predictions = load_sealed(args.directory / "unscored.npz", args.predictions_sha)
    label_ids = np.arange(CHUNK_SIZE)
    labels = label_ids % 10
    metrics = policy_metrics(predictions, label_ids, labels)
    atomic_write(args.directory / "synthetic-metrics.json",
                 canonical_json({"synthetic": True, **metrics}) + b"\n")


def main():
    protocol = json.loads(_PROTOCOL_PATH.read_text(encoding="utf-8"))
    recipe = TrainingConfig(
        **{key: protocol[key] for key in ("epochs", "effective_batch", "initial_lr", "momentum", "weight_decay")},
        physical_batch=protocol["effective_batch"],
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--seed", type=int, choices=protocol["seeds"], default=protocol["seeds"][0])
    phases = parser.add_subparsers(dest="command", required=True)
    training = phases.add_parser("synthetic-train")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--until-epoch", type=int, choices=(1, 2), default=2)
    training.set_defaults(action=_train)
    phases.add_parser("synthetic-infer").set_defaults(action=_infer)
    scoring = phases.add_parser("synthetic-score")
    scoring.add_argument("--predictions-sha", required=True)
    scoring.set_defaults(action=_score)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_sha):
        parser.error("--source-sha must be the full lowercase Git commit ID")
    args.config = replace(recipe, epochs=2, effective_batch=4, physical_batch=2)
    torch.set_num_threads(1)
    args.action(args)


if __name__ == "__main__":
    main()
