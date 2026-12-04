import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from aie332.checkpoints import load_checkpoint
from aie332.data import training_split
from aie332.model import CifarResNet20
from aie332.training import (
    TrainingConfig, augmented_image, epoch_ids, evaluate, fit, is_new_best, make_optimizer, update_group,
)


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_resnet20_shapes_shortcuts_and_finite_gradients():
    model = CifarResNet20()
    assert sum(p.numel() for p in model.parameters()) == 269722
    sample = torch.randn(2, 3, 32, 32)
    x = model.stem(sample)
    assert x.shape == (2, 16, 32, 32)
    for stage, shape in zip(model.stages, ((2, 16, 32, 32), (2, 32, 16, 16), (2, 64, 8, 8))):
        x = stage(x)
        assert x.shape == shape
    block = model.stages[1][0]
    z = torch.ones(1, 16, 32, 32)
    shortcut = block.shortcut(z)
    assert shortcut.shape == (1, 32, 16, 16)
    assert torch.equal(shortcut[:, 8:24], z[:, :, ::2, ::2])
    assert torch.count_nonzero(shortcut[:, :8]) == torch.count_nonzero(shortcut[:, 24:]) == 0
    assert model.stages[0][0].shortcut(z) is z
    logits = model(sample)
    assert logits.shape == (2, 10) and torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer = make_optimizer(model, TrainingConfig())
    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    assert id(model.head.weight) in decay_ids and id(model.head.bias) not in decay_ids
    assert id(model.stem[1].weight) not in decay_ids


def test_partial_accumulation_matches_one_full_update():
    inputs = torch.arange(20).view(5, 4).float() / 20
    labels = torch.tensor([0, 1, 1, 0, 1])
    baseline = nn.Linear(4, 2)
    accumulated = nn.Linear(4, 2)
    accumulated.load_state_dict(baseline.state_dict())
    full_optimizer = torch.optim.SGD(baseline.parameters(), lr=0.1)
    split_optimizer = torch.optim.SGD(accumulated.parameters(), lr=0.1)
    disabled = torch.amp.GradScaler("cpu", enabled=False)
    full_loss = update_group(baseline, full_optimizer, disabled, inputs, labels, 5, amp=False)
    split_loss = update_group(accumulated, split_optimizer, disabled, inputs, labels, 2, amp=False)
    assert split_loss == pytest.approx(full_loss)
    for a, b in zip(baseline.parameters(), accumulated.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_validation_freezes_batchnorm_and_keeps_earliest_tie():
    model = CifarResNet20().train()
    before = {name: b.clone() for name, b in model.named_buffers()}
    images = np.full((3, 32, 32, 3), 128, np.uint8)
    labels = np.array([0, 1, 2])
    value = evaluate(model, images, labels, [0, 2], ((0.5,) * 3, (0.2,) * 3), "cpu", 2)
    assert 0 <= value <= 1
    assert all(torch.equal(b, before[name]) for name, b in model.named_buffers())
    assert not model.training and not any(isinstance(x, nn.BatchNorm2d) and x.training for x in model.modules())
    assert is_new_best(0.6, 0.5) and not is_new_best(0.6, 0.6)


@pytest.fixture
def synthetic_run(tmp_path):
    images = np.random.default_rng(30).integers(0, 256, (8, 32, 32, 3), dtype=np.uint8)
    labels = np.arange(8) % 2
    split = training_split(labels, 1)
    config = TrainingConfig(epochs=2, effective_batch=4, physical_batch=2)
    options = dict(seed=17, source_sha="1" * 40, device="cpu")
    return tmp_path, images, labels, split, config, options


def test_interrupted_resume_exact_trajectory_and_log_rebuild(synthetic_run):
    root, images, labels, split, config, options = synthetic_run
    full = fit(images, labels, split, config, directory=root / "full", **options)
    interrupted = fit(images, labels, split, config, directory=root / "resume", until_epoch=1, **options)
    (root / "resume" / "epochs.jsonl").write_text("stale and duplicated log")
    (root / "resume" / "best.ckpt").unlink()
    resumed = fit(images, labels, split, config, directory=root / "resume", resume=True, **options)
    assert resumed["scheduler"] == full["scheduler"]
    assert resumed["history"][1]["lr"] == pytest.approx(config.initial_lr * (1 + math.cos(math.pi / 2)) / 2)
    assert resumed["best_epoch"] == full["best_epoch"]
    for field in ("model", "best_model"):
        for key in full[field]:
            torch.testing.assert_close(resumed[field][key], full[field][key], rtol=0, atol=0)
    for key, value in full["optimizer"]["state"].items():
        torch.testing.assert_close(
            resumed["optimizer"]["state"][key]["momentum_buffer"], value["momentum_buffer"], rtol=0, atol=0,
        )
    cleaned = lambda rows: [{k: v for k, v in row.items() if k != "wall_seconds"} for row in rows]
    assert cleaned(resumed["history"]) == cleaned(full["history"])
    assert interrupted["next_epoch"] == 1
    next_ids = epoch_ids(split.train, 17, 1)
    np.testing.assert_array_equal(next_ids, epoch_ids(split.train, 17, interrupted["next_epoch"]))
    example = int(next_ids[0])
    np.testing.assert_array_equal(
        augmented_image(images[example], 17, 1, example),
        augmented_image(images[example], 17, interrupted["next_epoch"], example),
    )
    log = [json.loads(row) for row in (root / "resume" / "epochs.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in log] == [0, 1]
    assert all(0 <= row["train_accuracy"] <= 1 and row["validation_loss"] >= 0 for row in log)
    assert (root / "resume" / "best.ckpt").is_file()


def test_reject_corruption_and_all_provenance_mismatches(synthetic_run):
    root, images, labels, split, config, options = synthetic_run
    state = fit(images, labels, split, config, directory=root, until_epoch=1, **options)
    checkpoint = root / "last.ckpt"
    for field in ("seed", "config_sha256", "source_sha", "split_sha256"):
        identity = dict(state["identity"])
        identity[field] = "wrong"
        with pytest.raises(ValueError, match="provenance"):
            load_checkpoint(checkpoint, identity)
    changed_labels = labels.copy()
    changed_labels[split.train[0]] ^= 1
    with pytest.raises(ValueError, match="inputs"):
        fit(images, changed_labels, split, config, directory=root, resume=True, **options)
    full_payload = checkpoint.read_bytes()
    for payload in (full_payload[:50], full_payload[:-1] + bytes([full_payload[-1] ^ 1])):
        checkpoint.write_bytes(payload)
        with pytest.raises(ValueError, match="integrity"):
            load_checkpoint(checkpoint, state["identity"])
