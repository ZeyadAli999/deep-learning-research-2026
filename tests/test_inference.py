import numpy as np
import pytest
import torch
from torch import nn

from aie332.data import training_split
from aie332.inference import (
    POLICIES, ViewCache, create_view_cache, cutoffs_from_scores, entropy, fit_validation_cutoffs, load_sealed,
    matched_masks, replay, seal_predictions, views,
)
from aie332.scoring import paired_analysis, policy_metrics


class CountingClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(3)
        self.forwards = 0

    def forward(self, image):
        self.forwards += len(image)
        logits = self.bn(image).mean(dim=(2, 3))
        return torch.cat([logits, torch.zeros(len(image), 7)], dim=1)


def test_view_order_and_reflection_without_edge_duplication():
    image = np.broadcast_to(np.arange(32, dtype=np.uint8)[None, None, :, None], (1, 32, 32, 3))
    identity, flip, left, right, up = views(image)
    assert identity is image
    np.testing.assert_array_equal(flip[0, 0, :, 0], np.arange(31, -1, -1))
    np.testing.assert_array_equal(left[0, 0, -4:, 0], [30, 31, 30, 29])
    np.testing.assert_array_equal(right[0, 0, :4, 0], [2, 1, 0, 1])
    rows = image.transpose(0, 2, 1, 3)
    np.testing.assert_array_equal(views(rows)[4][0, -4:, 0, 0], [30, 31, 30, 29])
    np.testing.assert_array_equal(up, image)


def test_cutoff_fit_uses_only_validation_views_and_strict_median():
    tied = cutoffs_from_scores([1, 1, 1, 3], [0, 2, 4, 6])
    assert (tied.clean, tied.noise) == (1, 3)
    assert (tied.clean_validation_rate, tied.noise_validation_rate) == (0.25, 0.5)
    train = np.random.default_rng(2).integers(0, 256, (12, 32, 32, 3), dtype=np.uint8)
    split = training_split(np.arange(12) % 4, 1)
    model = CountingClassifier().train()
    stats = ((0.5,) * 3, (0.2,) * 3)
    initial = fit_validation_cutoffs(model, train, split, stats, batch_size=3)
    assert model.forwards == 2 * len(split.validation)
    train[list(split.train)] = 0
    assert initial == fit_validation_cutoffs(model, train, split, stats, batch_size=3)
    assert not model.training and torch.equal(model.bn.running_mean, torch.zeros(3))


def test_exact_matched_budget_cache_work_and_label_free_artifact(tmp_path):
    images = np.zeros((120, 32, 32, 3), np.uint8)
    ids = np.arange(119, -1, -1)
    model = CountingClassifier().train()
    cache = create_view_cache(model, images, ids, ((0.,) * 3, (1.,) * 3), batch_size=17)
    assert cache.actual_forwards == model.forwards == 600
    assert not model.bn.training and int(model.bn.num_batches_tracked) == 0
    scored = replay(cache, cutoffs_from_scores([0., 0.], [3., 3.]))
    assert dict(zip(POLICIES, scored.logical_passes.sum(axis=1), strict=True)) == {
        "identity": 120, "fixed_three": 360, "fixed_five": 600,
        "clean_cutoff": 600, "noise_cutoff": 120,
        "entropy_rank": 360, "random": 360, "random_complement": 360,
    }
    assert model.forwards == 600
    rank, random, complement = matched_masks(ids, np.zeros(120))
    assert sorted(ids[rank].tolist()) == list(range(60))
    assert len(ids[random]) == len(ids[complement]) == 60
    assert np.array_equal(random, ~complement)
    assert np.array_equal(entropy([[0, 1]]), [0])
    path = tmp_path / "unscored.npz"
    checksum = seal_predictions(path, scored)
    with np.load(path, allow_pickle=False) as artifact:
        assert "labels" not in artifact.files
    assert np.array_equal(load_sealed(path, checksum).predictions, scored.predictions)
    with pytest.raises(ValueError, match="digest"):
        load_sealed(path, "wrong")
    with pytest.raises(ValueError, match="exact sealed"):
        policy_metrics(scored, ids[::-1], np.zeros(120, dtype=int))


def test_complement_expectation_flips_and_bootstrap():
    ids = np.arange(120)
    p = np.zeros((120, 5, 10), np.float32)
    p[:, 0, 0] = 1
    p[:, 1:, 1] = 1
    labels = ids % 3
    result = replay(ViewCache(ids, p, 600), cutoffs_from_scores([0], [0]))
    summary = policy_metrics(result, ids, labels)["policies"]
    for name in POLICIES:
        row = summary[name]
        assert row["helpful_flip_rate"] - row["harmful_flip_rate"] == pytest.approx(
            row["accuracy"] - summary["identity"]["accuracy"],
        )
    assert summary["random_expected"]["accuracy"] == pytest.approx(
        (summary["identity"]["accuracy"] + summary["fixed_five"]["accuracy"]) / 2,
    )
    shape = (3, 8, len(POLICIES), 20)
    correct = np.broadcast_to(np.arange(len(POLICIES))[None, None, :, None], shape)
    cost = np.full(shape, 360)
    cost[:, :, 3] = 600
    analysis = paired_analysis(correct, cost, draws=20)
    assert analysis["budget_drift_reduction"]["ci97_5"] == [2., 2.]
    assert analysis["accuracy_gain_pp"]["mean"] == pytest.approx((5 - 6.5) / 120 * 100)
