import json

import numpy as np
import pytest
import torch

from aie332.__main__ import _training_fixture
from aie332.pilot import load_pilot_inputs, official_training_manifest, parse_args, run_training
from aie332.preflight import compare_states
from aie332.provenance import file_digest
from aie332.training import TrainingConfig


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


def test_pilot_recovery_options_require_both_input_and_digest():
    arguments = ["--train-bundle", "steward", "--approved-manifest-sha256", "a" * 64,
                 "--source-sha", "b" * 40, "--output", "output"]
    assert parse_args(arguments).recovery_input is None
    with pytest.raises(SystemExit):
        parse_args(arguments + ["--recovery-input", "prior"])
    with pytest.raises(SystemExit):
        parse_args(arguments + ["--recovery-input", "prior", "--recovery-proof-sha256", "bad"])
    assert parse_args(arguments + ["--recovery-input", "prior", "--recovery-proof-sha256", "c" * 64])


def test_pilot_explicit_continuation_matches_reference_and_times_stages(tmp_path):
    images, labels, split = _training_fixture()
    config = TrainingConfig(epochs=2, effective_batch=4, physical_batch=2)
    options = dict(source_sha="a" * 40, device="cpu", input_manifest_sha="b" * 64, runtime_profile_sha="c" * 64)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        start = tmp_path / "start"
        initial, first_timing, comparison, _ = run_training(images, labels, split, config, output=start, **options)
        assert initial["next_epoch"] == 1 and comparison is None
        assert len(first_timing["start"]) == 1
        proof = start / "pilot-evidence.json"
        proof.write_text(json.dumps({
            "purpose": "train-validation pilot only", "stage": "start", "identity": initial["identity"],
            "input_manifest_sha256": options["input_manifest_sha"],
            "runtime_profile_sha256": options["runtime_profile_sha"],
            "artifacts_sha256": {"last.ckpt": file_digest(start / "last.ckpt")},
        }), encoding="utf-8")
        with pytest.raises(ValueError, match="evidence digest mismatch"):
            run_training(images, labels, split, config, output=tmp_path / "rejected",
                         recovery=start, proof_digest="0" * 64, **options)
        with pytest.raises(ValueError, match="runtime profile"):
            run_training(images, labels, split, config, output=tmp_path / "rejected-runtime",
                         recovery=start, proof_digest=file_digest(proof),
                         **{**options, "runtime_profile_sha": "f" * 64})
        continued, timing, comparison, recovery_seconds = run_training(
            images, labels, split, config, output=tmp_path / "resumed",
            recovery=start, proof_digest=file_digest(proof), **options,
        )
        assert continued["next_epoch"] == 2
        assert comparison["max_absolute_tensor_difference"] == 0
        assert recovery_seconds >= 0
        assert [row["epoch"] for row in timing["continuation"]] == [1]
        assert [row["epoch"] for row in timing["uninterrupted_reference"]] == [0, 1]
        for row in timing["uninterrupted_reference"]:
            assert all(row[key] >= 0 for key in ("training_seconds", "validation_seconds", "checkpoint_write_seconds"))
    finally:
        torch.set_num_threads(original_threads)
