import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from aie332.checkpoints import run_identity
from aie332.data import ordered_ids, training_split
from aie332.inference import POLICIES, ViewCache, load_sealed, seal_predictions
from aie332.preflight import runtime_profile_sha256
from aie332.provenance import digest, file_digest
from aie332.study import (
    CONDITIONS, SEEDS, check_runtime_profile, infer_seed, parse_args, read_approval, score_study,
    train_segment, write_json,
)
from aie332.training import TrainingConfig, fit


def test_training_runtime_rejects_a_changed_accelerator_or_precision():
    hardware = {"gpu": "Tesla T4", "amp": False, "vram_free_bytes": 4096}
    profile_sha = runtime_profile_sha256(hardware)
    approval = {"runtime_profile_sha256": profile_sha}
    assert check_runtime_profile(dict(hardware, vram_free_bytes=2048), approval) == profile_sha
    for changed in (dict(hardware, gpu="NVIDIA L4"), dict(hardware, amp=True)):
        with pytest.raises(ValueError, match="differs from approved profile"):
            check_runtime_profile(changed, approval)

SOURCE = "1" * 40
TRAIN_APPROVAL = "2" * 64
EVAL_LOCK = "3" * 64


@pytest.fixture
def frozen_run(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        images = np.random.default_rng(10).integers(0, 256, (8, 32, 32, 3), dtype=np.uint8)
        labels = np.arange(8) % 2
        split = training_split(labels, 2)
        config = TrainingConfig(epochs=2, effective_batch=4, physical_batch=2)
        options = {"seed": 17, "source_sha": SOURCE, "approval_sha": TRAIN_APPROVAL, "device": "cpu"}
        first, final = tmp_path / "first", tmp_path / "second"
        segment = train_segment(images, labels, split, config, output=first, until_epoch=1, **options)
        assert segment["next_epoch"] == 1
        assert not (first / "frozen.json").exists()
        last = first / "last.ckpt"
        resumed = train_segment(images, labels, split, config, output=final, until_epoch=2,
                                resume=(last, file_digest(last)), **options)
        yield images, labels, split, config, options, resumed, final
    finally:
        torch.set_num_threads(threads)


def test_full_training_freezes_validation_checkpoint_and_refuses_pilot(frozen_run, tmp_path):
    images, labels, split, config, options, resumed, final = frozen_run
    reference = fit(images, labels, split, config, seed=17, source_sha=SOURCE,
                    directory=tmp_path / "uninterrupted", device="cpu")
    for name, tensor in reference["model"].items():
        torch.testing.assert_close(tensor, resumed["model"][name], rtol=0, atol=0)
    frozen = json.loads((final / "frozen.json").read_text())
    assert frozen["best_sha256"] == file_digest(final / "best.ckpt")
    assert frozen["identity"]["study_approval_sha256"] == TRAIN_APPROVAL
    assert reference["identity"] == run_identity(17, asdict(config), SOURCE, split.sha256)
    prior = tmp_path / "uninterrupted" / "last.ckpt"
    with pytest.raises(ValueError, match="provenance"):
        train_segment(images, labels, split, config, output=tmp_path / "wrong", until_epoch=2,
                      resume=(prior, file_digest(prior)), **options)


def test_locked_pipeline_keeps_labels_separate_and_detects_tampering(frozen_run, tmp_path, monkeypatch):
    *_, final = frozen_run
    ids = np.array(ordered_ids(range(2400), "test"))
    ids_sha = digest(ids.tolist())
    frozen = json.loads((final / "frozen.json").read_text())
    targets = tmp_path / "images"
    targets.mkdir()
    np.save(targets / "ids.npy", ids)
    for condition in CONDITIONS:
        data = np.lib.format.open_memmap(targets / f"{condition}.npy", mode="w+", dtype=np.uint8,
                                        shape=(2400, 32, 32, 3))
        del data
    lock = {
        "target_sha256": {entry.name: file_digest(entry) for entry in targets.iterdir()},
        "source_sha": "4" * 40, "training_source_sha": SOURCE, "study_approval_sha256": TRAIN_APPROVAL,
        "training_split_sha256": frozen["identity"]["split_sha256"],
        "training_config_sha256": frozen["identity"]["config_sha256"],
        "ordered_ids_sha256": ids_sha,
        "frozen_sha256": {"17": file_digest(final / "frozen.json")},
    }
    labels_path = tmp_path / "labels.npz"
    np.savez(labels_path, ids=ids, labels=np.arange(2400) % 2)
    (targets / "labels.npz").touch()
    seals = tmp_path / "predictions"
    seed_dir = seals / "17"
    with pytest.raises(ValueError, match="image-only"):
        infer_seed(lock, EVAL_LOCK, 17, final, targets, seed_dir, "cpu")
    (targets / "labels.npz").unlink()
    with pytest.raises(ValueError, match="duplicate-screened manifest"):
        infer_seed(dict(lock, ordered_ids_sha256="0" * 64), EVAL_LOCK, 17, final, targets, seed_dir, "cpu")

    def fixture_cache(model, images, row_ids, stats, **_):
        assert images.shape == (2400, 32, 32, 3)
        probabilities = np.zeros((len(row_ids), 5, 10), dtype=np.float32)
        probabilities[:, 0, 0] = 1
        probabilities[:, 1:, 1] = 1
        return ViewCache(row_ids, probabilities, 5 * len(row_ids))

    monkeypatch.setattr("aie332.study.create_view_cache", fixture_cache)
    seal_hashes = {"17": infer_seed(lock, EVAL_LOCK, 17, final, targets, seed_dir, "cpu")}
    manifest = json.loads((seed_dir / "seal.json").read_text())
    # Replicate only synthetic predictions to exercise every locked score cell.
    for seed in SEEDS[1:]:
        for condition in CONDITIONS:
            target = seals / str(seed) / f"{condition}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((seed_dir / target.name).read_bytes())
        seal_hashes[str(seed)] = write_json(seals / str(seed) / "seal.json", dict(manifest, seed=seed))

    label_sha = file_digest(labels_path)
    result, examples = score_study(EVAL_LOCK, seals, seal_hashes, labels_path, label_sha, ids_sha256=ids_sha)
    assert set(result["families"]) == {"blur", "digital"}
    assert set(result["results"]["17"]) == set(CONDITIONS)
    assert set(result["paired"]) == {"accuracy_gain_pp", "budget_drift_reduction"}
    assert result["actual_cache_forwards"] == 288000
    assert np.asarray(result["paired_inputs"]["correct"]).shape == (3, 8, len(POLICIES), 20)
    assert all(len(row["helpful"]) == len(row["harmful"]) == 2 for row in examples.values())
    condition = CONDITIONS[0]
    sealed = seed_dir / f"{condition}.npz"
    prediction = load_sealed(sealed, manifest["prediction_sha256"][condition])
    assert (prediction.logical_passes[[1, 5, 6, 7]].reshape(4, 20, 120).sum(axis=2) == 360).all()
    assert np.array_equal(prediction.selected[6], ~prediction.selected[7])
    assert result["results"]["17"][condition]["actual_cache_forwards"] == 12000
    assert set(result["results"]["17"][condition]["policies"]) == set(POLICIES) | {"random_expected"}
    sealed.write_bytes(b"tampered")
    # The missing label file would fail if the code opened it before validating the seal.
    with pytest.raises(ValueError, match="Prediction artifact digest"):
        score_study(EVAL_LOCK, seals, seal_hashes, tmp_path / "absent", label_sha, ids_sha256=ids_sha)

    manifest["prediction_sha256"][condition] = seal_predictions(
        sealed, replace(prediction, actual_cache_forwards=11999),
    )
    seal_hashes["17"] = write_json(seed_dir / "seal.json", manifest)
    with pytest.raises(ValueError, match="schema or cache cost"):
        score_study(EVAL_LOCK, seals, seal_hashes, tmp_path / "absent", label_sha, ids_sha256=ids_sha)


def test_stage_approval_is_bound_to_scope_source_and_protocol(tmp_path):
    approval = tmp_path / "approval.json"
    sha = write_json(approval, {
        "scope": "full-training", "source_sha": SOURCE, "approval_reference": "synthetic-test",
        "protocol_sha256": file_digest("configs/protocol.json"),
    })
    assert read_approval(approval, sha, "full-training", SOURCE)["source_sha"] == SOURCE
    with pytest.raises(ValueError, match="stage and pinned source"):
        read_approval(approval, sha, "locked-inference", SOURCE)
    with pytest.raises(ValueError, match="unverified"):
        read_approval(approval, EVAL_LOCK, "full-training", SOURCE)
    with pytest.raises(SystemExit):
        parse_args(["infer", "--labels", "private.npz"])
