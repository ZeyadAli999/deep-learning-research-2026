import json

import numpy as np
import pytest
import torch

from aie332.pilot import load_pilot_inputs, official_training_manifest
from aie332.preflight import compare_states
from aie332.provenance import file_digest


def test_full_size_pilot_label_manifest_uses_train_ids_only():
    labels = np.repeat(np.arange(10), 5000)
    manifest = official_training_manifest(labels)
    assert len(manifest.train) == 45000
    assert len(manifest.validation) == 5000
    np.testing.assert_array_equal(np.bincount(labels[list(manifest.validation)]), [500] * 10)
    assert not set(manifest.train) & set(manifest.validation)
    for bad in (labels[:-1], labels.astype(float), np.zeros(50000, dtype=int)):
        with pytest.raises(ValueError, match="balanced"):
            official_training_manifest(bad)


def test_recovery_comparison_checks_optimizer_values_with_declared_tolerances():
    fields = ("identity", "config", "runtime", "history", "next_epoch", "inputs_sha256", "stats",
              "best_epoch", "best_accuracy", "model", "best_model", "optimizer", "scheduler", "scaler", "rng")
    reference = dict.fromkeys(fields)
    reference["optimizer"] = {"state": {0: {"momentum_buffer": torch.tensor([1.0])}}}
    resumed = dict(reference, optimizer={"state": {0: {"momentum_buffer": torch.tensor([1.0000002])}}})
    assert 0 < compare_states(resumed, reference)["max_absolute_tensor_difference"] < 1e-6
    resumed["optimizer"]["state"][0]["momentum_buffer"][0] = 1.01
    with pytest.raises(AssertionError):
        compare_states(resumed, reference)


def test_pilot_fails_closed_on_wrong_scope_and_additional_members(tmp_path):
    np.save(tmp_path / "train-images.npy", np.zeros((1, 32, 32, 3), dtype=np.uint8))
    np.save(tmp_path / "train-labels.npy", np.zeros(1, dtype=np.uint8))
    manifest = tmp_path / "pilot-input.json"
    manifest.write_text(json.dumps({"scope": "synthetic-fixture"}), encoding="utf-8")
    with pytest.raises(ValueError, match="approved digest"):
        load_pilot_inputs(tmp_path, "0" * 64)
    with pytest.raises(ValueError, match="approved train-only"):
        load_pilot_inputs(tmp_path, file_digest(manifest))
    (tmp_path / "unexpected.npy").touch()
    with pytest.raises(ValueError, match="exactly"):
        load_pilot_inputs(tmp_path, file_digest(manifest))
