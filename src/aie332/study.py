"""Gated private Kaggle entry points for full training, locked inference and steward scoring."""

import argparse
import json
import re
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .checkpoints import load_checkpoint, run_identity
from .data import ordered_ids
from .inference import (
    CHUNK_SIZE, POLICIES, Cutoffs, create_view_cache, fit_validation_cutoffs, load_sealed, matched_masks, replay,
    seal_predictions,
)
from .model import CifarResNet20
from .pilot import load_pilot_inputs
from .preflight import runtime, runtime_profile_sha256
from .provenance import atomic_write, canonical_json, digest, file_digest
from .scoring import chunk_totals, paired_analysis, policy_metrics
from .training import TrainingConfig, fit

SEEDS = (17, 41, 83)
CORRUPTIONS = ("motion_blur", "defocus_blur", "jpeg_compression", "pixelate")
CONDITIONS = tuple(f"{name}-{severity}" for name in CORRUPTIONS for severity in (2, 4))
SUBSET = 2400


def verified(path, expected):
    if (not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)
            or path.is_symlink() or not path.is_file() or file_digest(path) != expected):
        raise ValueError(f"Missing or unverified file: {path.name}")
    return path


def read_json(path, expected):
    return json.loads(verified(path, expected).read_text(encoding="utf-8"))


def write_json(path, value):
    atomic_write(path, canonical_json(value) + b"\n")
    return file_digest(path)


def read_approval(path, sha, scope, source_sha):
    approval = read_json(path, sha)
    if (not re.fullmatch(r"[0-9a-f]{40}", source_sha) or approval.get("source_sha") != source_sha
            or approval.get("scope") != scope or not approval.get("approval_reference")):
        raise ValueError("Approval does not match stage and pinned source")
    verified(Path(__file__).resolve().parents[2] / "configs" / "protocol.json",
             approval.get("protocol_sha256"))
    return approval


def check_runtime_profile(hardware, approval):
    observed = runtime_profile_sha256(hardware)
    if observed != approval["runtime_profile_sha256"]:
        raise ValueError(f"Runtime differs from approved profile: {observed}")
    return observed


def train_segment(images, labels, split, config, *, seed, source_sha, approval_sha, output, device,
                  until_epoch, resume=None, timing=None):
    """Advance a single seed, then freeze the validation-selected model and cutoffs."""
    identity = run_identity(seed, asdict(config), source_sha, split.sha256)
    identity["study_approval_sha256"] = approval_sha
    output.mkdir(parents=True, exist_ok=False)
    if resume:
        checkpoint = verified(*resume)
        load_checkpoint(checkpoint, identity)
        atomic_write(output / "last.ckpt", checkpoint.read_bytes())
    state = fit(images, labels, split, config, seed=seed, source_sha=source_sha, device=device,
                directory=output, until_epoch=until_epoch, resume=resume is not None, stage_timings=timing,
                study_approval_sha256=approval_sha)
    if state["next_epoch"] == config.epochs:
        model = CifarResNet20().to(device)
        model.load_state_dict(state["best_model"])
        cutoffs = fit_validation_cutoffs(model, images, split, state["stats"], device=device,
                                         batch_size=config.physical_batch)
        write_json(output / "frozen.json", {
            "identity": identity, "best_sha256": file_digest(output / "best.ckpt"),
            "stats": state["stats"], "config": asdict(config), "cutoffs": asdict(cutoffs),
        })
    return state


def target_ids(files):
    if set(files) != {"ids.npy", *(f"{name}.npy" for name in CONDITIONS)}:
        raise ValueError("Expected the locked eight-condition image bundle")
    return files["ids.npy"]


def checked_ids(ids, expected_sha256):
    if (ids.shape != (SUBSET,) or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= 10000)) or len(np.unique(ids)) != SUBSET
            or list(ids) != ordered_ids(ids, "test")):
        raise ValueError("Expected the locked original IDs in test hash order")
    if digest(ids.tolist()) != expected_sha256:
        raise ValueError("Ordered IDs differ from the steward-verified duplicate-screened manifest")
    return ids


def infer_seed(lock, lock_sha, seed, model_dir, targets, output, device):
    """Seal one seed's predictions from a strictly image-only input."""
    files = lock["target_sha256"]
    ids_sha = target_ids(files)
    if {path.name for path in targets.iterdir()} != set(files):
        raise ValueError("Inference requires an image-only target bundle")
    ids = checked_ids(np.load(verified(targets / "ids.npy", ids_sha), allow_pickle=False),
                      lock["ordered_ids_sha256"])
    pixels = {}
    for condition in CONDITIONS:
        name = f"{condition}.npy"
        images = np.load(verified(targets / name, files[name]), mmap_mode="r", allow_pickle=False)
        if images.shape != (SUBSET, 32, 32, 3) or images.dtype != np.uint8:
            raise ValueError(f"Invalid locked image array: {name}")
        pixels[condition] = images
    model_approval = lock["frozen_sha256"][str(seed)]
    frozen = read_json(model_dir / "frozen.json", model_approval)
    identity = frozen["identity"]
    if (identity["seed"] != seed or identity["source_sha"] != lock["training_source_sha"]
            or identity["study_approval_sha256"] != lock["study_approval_sha256"]
            or identity["split_sha256"] != lock["training_split_sha256"]
            or identity["config_sha256"] != lock["training_config_sha256"]
            or identity["config_sha256"] != digest(frozen["config"])):
        raise ValueError("Frozen model does not match the study lock")
    best = load_checkpoint(verified(model_dir / "best.ckpt", frozen["best_sha256"]), identity)
    model = CifarResNet20().to(device)
    model.load_state_dict(best["model"])
    cutoffs = Cutoffs(**frozen["cutoffs"])
    output.mkdir(parents=True, exist_ok=False)
    prediction_hashes = {}
    for condition, images in pixels.items():
        cache = create_view_cache(model, images, ids, frozen["stats"], device=device,
                                  batch_size=frozen["config"]["physical_batch"])
        prediction_hashes[condition] = seal_predictions(output / f"{condition}.npz", replay(cache, cutoffs))
    return write_json(output / "seal.json", {
        "seed": seed, "lock_sha256": lock_sha, "prediction_sha256": prediction_hashes,
    })


def check_sealed_payload(result, ids_sha256):
    ids = checked_ids(result.ids, ids_sha256)
    shape = (len(POLICIES), len(ids))
    if (result.predictions.shape != shape or result.predictions.dtype.kind not in "iu"
            or np.any((result.predictions < 0) | (result.predictions >= 10))
            or result.selected.shape != shape or result.selected.dtype != np.bool_
            or result.logical_passes.shape != shape or result.logical_passes.dtype.kind not in "iu"
            or result.entropy.shape != ids.shape or not np.isfinite(result.entropy).all()
            or result.actual_cache_forwards != 5 * len(ids)):
        raise ValueError("Sealed predictions have an invalid schema or cache cost")
    allocation = result.selected
    if allocation[0].any() or not allocation[1:3].all():
        raise ValueError("Sealed baseline allocation mismatch")
    expected_passes = 1 + 4 * allocation.astype(np.int16)
    expected_passes[1] = 3
    if not np.array_equal(result.logical_passes, expected_passes):
        raise ValueError("Sealed logical pass accounting mismatch")
    for begin in range(0, len(ids), CHUNK_SIZE):
        chunk = slice(begin, begin + CHUNK_SIZE)
        expected = matched_masks(ids[chunk], result.entropy[chunk])
        if (not np.array_equal(allocation[5:8, chunk], expected)
                or not np.all(result.logical_passes[[1, 5, 6, 7], chunk].sum(axis=1) == 360)):
            raise ValueError("Sealed matched masks or chunk budget mismatch")
    return result


def locked_seals(lock_sha, seals, seal_hashes, ids_sha256):
    if set(seal_hashes) != set(map(str, SEEDS)):
        raise ValueError("Expected exactly three seed seals")
    predictions = {}
    for seed in SEEDS:
        directory = seals / str(seed)
        manifest = read_json(directory / "seal.json", seal_hashes[str(seed)])
        if (manifest["lock_sha256"] != lock_sha or manifest["seed"] != seed
                or set(manifest["prediction_sha256"]) != set(CONDITIONS)):
            raise ValueError("Incomplete or mismatched prediction seal")
        predictions[seed] = {
            name: check_sealed_payload(
                load_sealed(directory / f"{name}.npz", manifest["prediction_sha256"][name]), ids_sha256,
            )
            for name in CONDITIONS
        }
    return predictions


def score_study(lock_sha, seals, seal_hashes, label_path, labels_sha, *, ids_sha256):
    """Verify every seal before opening the steward-only labels."""
    predictions = locked_seals(lock_sha, seals, seal_hashes, ids_sha256)
    with np.load(verified(label_path, labels_sha), allow_pickle=False) as bundle:
        if set(bundle.files) != {"ids", "labels"}:
            raise ValueError("Expected the steward-only IDs and labels")
        ids, labels = checked_ids(bundle["ids"], ids_sha256), bundle["labels"]
    shape = (len(SEEDS), len(CONDITIONS), len(POLICIES), SUBSET // CHUNK_SIZE)
    correct, cost = np.empty(shape, dtype=np.int64), np.empty(shape, dtype=np.int64)
    results, examples = {}, {}
    for i, seed in enumerate(SEEDS):
        results[str(seed)] = {}
        for j, condition in enumerate(CONDITIONS):
            result = predictions[seed][condition]
            results[str(seed)][condition] = policy_metrics(result, ids, labels)
            correct[i, j], cost[i, j] = chunk_totals(result, ids, labels)
            delta = (correct[i, j].sum(axis=1) - correct[i, j, 0].sum()) / SUBSET
            for k, policy in enumerate(POLICIES):
                summary = results[str(seed)][condition]["policies"][policy]
                if not np.isclose(delta[k], summary["helpful_flip_rate"] - summary["harmful_flip_rate"]):
                    raise ValueError("Flip accounting mismatch")
            if seed == 17 and condition.endswith("-4"):
                baseline, ranked = result.predictions[[0, 5]] == labels
                examples[condition] = {
                    direction: ordered_ids(ids[mask], "flip-examples")[:2]
                    for direction, mask in (("harmful", baseline & ~ranked), ("helpful", ~baseline & ranked))
                }
    families = {}
    for name, indices in (("blur", slice(0, 4)), ("digital", slice(4, 8))):
        accuracy = correct[:, indices].mean(axis=-1) / CHUNK_SIZE
        passes = cost[:, indices].mean(axis=-1) / CHUNK_SIZE
        families[name] = [{
            "seed": seed,
            "budget_drift_reduction": float((abs(passes[i, :, 3] - 3) - abs(passes[i, :, 4] - 3)).mean()),
            "accuracy_gain_pp": float(100 * (accuracy[i, :, 5] - accuracy[i, :, 6:8].mean(axis=1)).mean()),
            "policies": {policy: {
                "accuracy": float(accuracy[i, :, k].mean()),
                "passes": float(passes[i, :, k].mean()),
            } for k, policy in enumerate(POLICIES)},
        } for i, seed in enumerate(SEEDS)]
    summary = {}
    metrics = ("accuracy", "error", "passes", "signed_deviation", "absolute_deviation",
               "harmful_flip_rate", "helpful_flip_rate", "selected_rate")
    for condition in CONDITIONS:
        summary[condition] = {}
        for policy in (*POLICIES, "random_expected"):
            values = np.array([[results[str(seed)][condition]["policies"][policy][key] for key in metrics]
                               for seed in SEEDS])
            summary[condition][policy] = {
                key: {"mean": float(mean), "sample_sd": float(sd)}
                for key, mean, sd in zip(metrics, values.mean(axis=0), values.std(axis=0, ddof=1), strict=True)
            }
    return {"lock_sha256": lock_sha, "label_sha256": labels_sha, "seal_sha256": seal_hashes,
            "results": results, "condition_summary": summary, "families": families,
            "actual_cache_forwards": sum(row["actual_cache_forwards"] for seed in results.values()
                                         for row in seed.values()),
            "paired_inputs": {"seeds": SEEDS, "conditions": CONDITIONS, "policies": POLICIES,
                              "chunk_size": CHUNK_SIZE, "correct": correct.tolist(),
                              "logical_forwards": cost.tolist()},
            "paired": paired_analysis(correct, cost)}, examples


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("train", "infer", "score"):
        command = commands.add_parser(stage)
        command.add_argument("--approval", type=Path, required=True)
        command.add_argument("--approval-sha256", required=True)
        command.add_argument("--source-sha", required=True)
        command.add_argument("--output", type=Path, required=True)
        if stage != "score":
            command.add_argument("--seed", type=int, choices=SEEDS, required=True)
        if stage == "train":
            command.add_argument("--train-bundle", type=Path, required=True)
            command.add_argument("--until-epoch", type=int, choices=range(1, 31), required=True)
            command.add_argument("--resume", type=Path)
            command.add_argument("--resume-sha256")
        elif stage == "infer":
            command.add_argument("--model-dir", type=Path, required=True)
            command.add_argument("--targets", type=Path, required=True)
        else:
            command.add_argument("--eval-lock", type=Path, required=True)
            command.add_argument("--seals", type=Path, required=True)
            command.add_argument("--labels", type=Path, required=True)
    return parser.parse_args(argv)


def main():
    args = parse_args()
    scopes = {"train": "full-training", "infer": "locked-inference", "score": "locked-scoring"}
    approval = read_approval(args.approval, args.approval_sha256, scopes[args.stage], args.source_sha)
    if args.stage == "score":
        lock_sha = approval["eval_lock_sha256"]
        lock = read_approval(args.eval_lock, lock_sha, scopes["infer"], args.source_sha)
        if args.output.exists():
            raise ValueError("Use a fresh scoring directory")
        result, examples = score_study(lock_sha, args.seals, approval["seals_sha256"], args.labels,
                                       approval["labels_sha256"], ids_sha256=lock["ordered_ids_sha256"])
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "results.json", result)
        write_json(args.output / "private-flip-ids.json", examples)
        return
    if not args.output.resolve().is_relative_to("/kaggle/working"):
        raise ValueError("Training and inference outputs must stay under Kaggle working")
    hardware = runtime()
    started = time.monotonic()
    if args.stage == "train":
        profile = approval["training_profile"]
        if type(profile["amp"]) is not bool or profile["physical_batch"] not in (16, 32, 64, 128):
            raise ValueError("Expected an approved pilot precision and physical batch")
        if (args.resume is None) != (args.resume_sha256 is None):
            raise ValueError("Supply both the checkpoint path and its approved digest")
        config = TrainingConfig(physical_batch=profile["physical_batch"], amp=profile["amp"])
        hardware["amp"] = config.amp
        profile_sha = check_runtime_profile(hardware, approval)
        images, labels, split = load_pilot_inputs(args.train_bundle, approval["train_manifest_sha256"])
        if split.sha256 != approval["split_sha256"]:
            raise ValueError("Training split differs from the approved split")
        torch.cuda.reset_peak_memory_stats()
        timings = []
        state = train_segment(
            images, labels, split, config, seed=args.seed, source_sha=args.source_sha,
            approval_sha=args.approval_sha256, output=args.output, device="cuda:0", until_epoch=args.until_epoch,
            resume=(args.resume, args.resume_sha256) if args.resume else None, timing=timings,
        )
        evidence = {
            "completed_epochs": state["next_epoch"], "identity": state["identity"], "timings": timings,
            "runtime_profile_sha256": profile_sha,
            "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
            "artifact_sha256": {path.name: file_digest(path) for path in args.output.iterdir()},
        }
    else:
        profile_sha = check_runtime_profile(hardware, approval)
        torch.cuda.reset_peak_memory_stats()
        seal_sha = infer_seed(approval, args.approval_sha256, args.seed, args.model_dir, args.targets,
                              args.output, "cuda:0")
        evidence = {
            "seal_sha256": seal_sha, "runtime_profile_sha256": profile_sha,
            "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
        }
    write_json(args.output / "run-evidence.json", {
        **evidence, "runtime": hardware, "wall_seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    main()
