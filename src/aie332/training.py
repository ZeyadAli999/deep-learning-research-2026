"""Fixed-recipe training and validation, with epoch-boundary replay."""

import hashlib
import math
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .checkpoints import (
    capture_rng, load_checkpoint, materialize_derived, restore_rng, run_identity, write_run_artifacts,
)
from .data import channel_stats
from .model import CifarResNet20
from .provenance import digest


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 30
    effective_batch: int = 128
    physical_batch: int = 128
    initial_lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 0.0005
    amp: bool = False

    def __post_init__(self):
        if (self.epochs < 1 or self.physical_batch < 1 or self.effective_batch < 1
                or self.effective_batch % self.physical_batch):
            raise ValueError("Physical batch must divide the positive effective batch")


def seed_run(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def epoch_ids(ids, seed, epoch):
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch])))
    return generator.permutation(np.asarray(ids, dtype=np.int64))


def augmented_image(image, seed, epoch, image_id):
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch, image_id])))
    y, x = generator.integers(0, 9, size=2)
    padded = np.pad(image, ((4, 4), (4, 4), (0, 0)), mode="reflect")
    crop = padded[y:y + 32, x:x + 32]
    return crop[:, ::-1] if generator.random() < 0.5 else crop


def normalized(images, stats, device):
    tensor = torch.as_tensor(np.ascontiguousarray(images), device=device).permute(0, 3, 1, 2)
    mean, std = [
        torch.as_tensor(value, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        for value in stats
    ]
    return (tensor.float().div(255) - mean) / std


def make_optimizer(model, config):
    decay = {id(layer.weight) for layer in model.modules() if isinstance(layer, (nn.Conv2d, nn.Linear))}
    return torch.optim.SGD([
        {"params": [p for p in model.parameters() if id(p) in decay], "weight_decay": config.weight_decay},
        {"params": [p for p in model.parameters() if id(p) not in decay], "weight_decay": 0.0},
    ], lr=config.initial_lr, momentum=config.momentum)


def update_group(model, optimizer, scaler, inputs, labels, physical_batch, *, amp, count_correct=False):
    """One effective-batch update, weighted by example count, including partial groups."""
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    correct = 0
    for x, y in zip(inputs.split(physical_batch), labels.split(physical_batch), strict=True):
        with torch.autocast(device_type=inputs.device.type, enabled=amp):
            logits = model(x)
            loss_sum = F.cross_entropy(logits, y, reduction="sum")
        if not torch.isfinite(loss_sum):
            raise ValueError("Nonfinite training loss")
        scaler.scale(loss_sum / len(labels)).backward()
        total_loss += loss_sum.detach().item()
        if count_correct:
            correct += int((logits.detach().argmax(1) == y).sum())
    if not amp and any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("Nonfinite gradient")
    scaler.step(optimizer)
    scaler.update()
    return (total_loss, correct) if count_correct else total_loss / len(labels)


@torch.inference_mode()
def evaluate(model, images, labels, ids, stats, device, batch_size, *, include_loss=False):
    model.eval()
    correct = 0
    total_loss = 0.0
    for start in range(0, len(ids), batch_size):
        batch = list(ids[start:start + batch_size])
        logits = model(normalized(images[batch], stats, device)).float()
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite validation predictions")
        targets = torch.as_tensor(labels[batch], dtype=torch.long, device=device)
        correct += int((logits.argmax(1) == targets).sum())
        if include_loss:
            total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
    accuracy = correct / len(ids)
    return (accuracy, total_loss / len(ids)) if include_loss else accuracy


def is_new_best(accuracy, best_accuracy):
    return accuracy > best_accuracy


def _model_snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def fit(images, labels, split, config, *, seed, source_sha, directory, device, until_epoch=None, resume=False,
        stage_timings=None, study_approval_sha256=None):
    """Fit explicit train/validation inputs, optionally binding the full-study approval."""
    device = torch.device(device)
    if config.amp and device.type != "cuda":
        raise ValueError("AMP requires an approved CUDA runtime")
    if not split.validation or sorted(split.train + split.validation) != list(range(len(images))):
        raise ValueError("Training inputs must be fully partitioned into disjoint train and validation IDs")
    if len(labels) != len(images):
        raise ValueError("Training labels and images must align")
    stop = config.epochs if until_epoch is None else until_epoch
    if not 0 < stop <= config.epochs:
        raise ValueError("Invalid epoch boundary")
    directory = Path(directory)
    last = directory / "last.ckpt"
    if last.exists() != resume:
        raise ValueError("Choose a fresh run directory or explicitly request resume")
    metadata = asdict(config)
    runtime = {
        "device": device.type, "torch": str(torch.__version__), "numpy": np.__version__,
        "python": platform.python_version(), "deterministic": torch.are_deterministic_algorithms_enabled(),
    }
    if device.type == "cuda":
        runtime.update({
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
            "cudnn": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        })
    identity = run_identity(seed, metadata, source_sha, split.sha256)
    if study_approval_sha256 is not None:
        identity["study_approval_sha256"] = study_approval_sha256
    seed_run(seed, device)
    model = CifarResNet20().to(device)
    optimizer = make_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: (1 + math.cos(math.pi * epoch / config.epochs)) / 2,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=config.amp)
    stats = channel_stats(images, split)
    inputs_sha256 = hashlib.sha256()
    for values in (images, labels):
        inputs_sha256.update(f"{values.dtype}:{values.shape}".encode("ascii"))
        inputs_sha256.update(memoryview(np.ascontiguousarray(values)).cast("B"))
    inputs_sha256 = inputs_sha256.hexdigest()
    history = []
    best_accuracy, best_epoch, best_model = -1.0, None, None
    start = 0
    if resume:
        state = load_checkpoint(last, identity)
        if state["runtime"] != runtime or state["inputs_sha256"] != inputs_sha256 or state["stats"] != stats:
            raise ValueError("Checkpoint runtime, inputs or normalization mismatch")
        start = state["next_epoch"]
        if start > stop:
            raise ValueError("Requested horizon precedes saved epoch")
        history = state["history"]
        best_accuracy, best_epoch, best_model = (
            state["best_accuracy"], state["best_epoch"], state["best_model"],
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], device)
        materialize_derived(directory, state)

    for epoch in range(start, stop):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        ids = epoch_ids(split.train, seed, epoch)
        weighted_loss = 0.0
        train_correct = 0
        for offset in range(0, len(ids), config.effective_batch):
            group = ids[offset:offset + config.effective_batch]
            pixels = np.stack([augmented_image(images[i], seed, epoch, int(i)) for i in group])
            x = normalized(pixels, stats, device)
            y = torch.as_tensor(labels[group], dtype=torch.long, device=device)
            loss, correct = update_group(
                model, optimizer, scaler, x, y, config.physical_batch, amp=config.amp, count_correct=True,
            )
            weighted_loss += loss
            train_correct += correct
        if stage_timings is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        training_finished = time.perf_counter()
        accuracy, validation_loss = evaluate(
            model, images, labels, split.validation, stats, device, config.physical_batch, include_loss=True,
        )
        if stage_timings is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        validation_finished = time.perf_counter()
        if is_new_best(accuracy, best_accuracy):
            best_accuracy, best_epoch, best_model = accuracy, epoch, _model_snapshot(model)
        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        history.append({
            "seed": seed, "epoch": epoch, "lr": lr, "train_loss": weighted_loss / len(ids),
            "train_accuracy": train_correct / len(ids), "validation_loss": validation_loss,
            "validation_accuracy": accuracy, "order_sha256": digest(ids.tolist()),
            "wall_seconds": time.perf_counter() - started,
        })
        state = {
            "identity": identity, "config": metadata, "runtime": runtime, "stats": stats,
            "inputs_sha256": inputs_sha256,
            "next_epoch": epoch + 1, "history": history,
            "best_accuracy": best_accuracy, "best_epoch": best_epoch, "best_model": best_model,
            "model": _model_snapshot(model), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": capture_rng(device),
        }
        checkpoint_started = time.perf_counter()
        write_run_artifacts(directory, state)
        if stage_timings is not None:
            stage_timings.append({
                "epoch": epoch,
                "training_seconds": training_finished - started,
                "validation_seconds": validation_finished - training_finished,
                "checkpoint_write_seconds": time.perf_counter() - checkpoint_started,
            })
    return state
