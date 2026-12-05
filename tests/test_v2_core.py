import numpy as np
import pytest
import torch

from aie332.v2 import benefit
from aie332.v2.analysis import condition_counts, oracle_correct, paired_bootstrap, primary_tensor, rate, score_chunk, secondary_summary
from aie332.v2.benefit import Predictor, Scaler, fit_predictor, identity_features, signed_targets
from aie332.v2.design import ARCHITECTURES, CHUNK, CONDITIONS, LAMBDAS, PRIMARY, SEEDS, DevelopmentSplit, development_split, evaluation_ids
from aie332.v2.model import CifarMobileNetV2
from aie332.v2.policies import policy_keys, random_masks, rank_mask, replay_chunk
from aie332.v2.shards import ShardKey


def toy_cache(n=120):
    classes = np.tile([0, 1, 0, 1], n // 4)
    after = np.tile([1, 0, 0, 2], n // 4)
    cache = np.empty((n, 5, 10), dtype=np.float32)
    for view in range(5):
        cache[:, view] = np.eye(10, dtype=np.float32)[classes if view == 0 else after]
    return cache


@pytest.fixture
def models():
    full = Predictor(Scaler((0., 0., 0.), (1., 1., 1.)), (0.,) * 26, LAMBDAS[0], False)
    reduced = Predictor(Scaler((0.,), (1.,)), (0.,) * 4, LAMBDAS[0], True)
    return full, reduced


def test_mobile_shapes_parameters_macs_and_bn():
    torch.manual_seed(17)
    network = CifarMobileNetV2()
    shapes, macs = [], []
    for stage in network.stages:
        stage.register_forward_hook(lambda _, args, y: shapes.append(tuple(y.shape[1:])))
    def record(layer, args, y):
        if isinstance(layer, torch.nn.Conv2d):
            macs.append(y[0].numel() * layer.in_channels // layer.groups * np.prod(layer.kernel_size))
        else:
            macs.append(layer.in_features * layer.out_features)
    for layer in network.modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            layer.register_forward_hook(record)
    logits = network(torch.randn(2, 3, 32, 32))
    logits.square().mean().backward()
    assert logits.shape == (2, 10) and torch.isfinite(logits).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters())
    assert shapes == [(8, 32, 32), (16, 32, 32), (16, 16, 16), (32, 8, 8), (48, 8, 8), (80, 4, 4), (160, 4, 4)]
    assert (int(sum(p.numel() for p in network.parameters())), int(sum(macs))) == (700490, 27969024)
    network.eval()
    before = {k: v.clone() for k, v in network.state_dict().items()}
    with torch.inference_mode():
        network(torch.randn(3, 3, 32, 32))
    assert all(torch.equal(v, network.state_dict()[k]) for k, v in before.items())


def test_disjoint_deterministic_splits_and_grid():
    labels = np.repeat(np.arange(10), 4)
    ids = np.arange(len(labels))
    split = development_split(ids, labels, fit_per_class=3, validation_per_class=1)
    assert split == development_split(ids[::-1], labels[::-1], fit_per_class=3, validation_per_class=1)
    assert not set(split.fit) & set(split.validate)
    assert len(split.fit) == 30 and len(split.validate) == 10
    proposal = evaluation_ids(np.array([1, 2]), np.array([3, 4]), total=160, count=120)
    assert len(proposal) == len(set(proposal)) == CHUNK
    assert not set(proposal) & {1, 2, 3, 4}
    assert len(CONDITIONS) == 75 and len(PRIMARY) == 45 and len(policy_keys()) == 22


def test_outcomes_ties_and_identity_only():
    cache = toy_cache()
    assert signed_targets(cache, np.zeros(120, int))[:4].tolist() == [-1, 1, 0, 0]
    assert np.array_equal(identity_features(cache[:, 0]), identity_features(toy_cache()[:, 0]))
    tie = np.full((1, 5, 10), 0.1, dtype=np.float32)
    assert benefit.prefix_classes(tie).tolist() == [[0, 0, 0, 0, 0]]
    with pytest.raises(ValueError, match='one view'):
        identity_features(cache)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -0.2, 0.8, 1.2])
def test_probability_guards(bad):
    p = np.full((3, 10), 0.1, dtype=np.float32)
    p[0, 1] = bad
    with pytest.raises(ValueError, match='Invalid FP32'):
        identity_features(p)


def test_analytic_gradient_and_extreme_logit_stability():
    x = np.random.default_rng(18).normal(size=(30, 4))
    y = np.arange(len(x)) % 3
    theta = np.linspace(-2, 2, 8)
    _, analytic = benefit.objective(theta, x, y, 0.01)
    directions = np.eye(8) * 1e-5
    central = [(benefit.objective(theta + d, x, y, 0.01)[0]
                - benefit.objective(theta - d, x, y, 0.01)[0]) / 2e-5 for d in directions]
    np.testing.assert_allclose(analytic, central, atol=1e-8, rtol=1e-6)
    assert np.isfinite(benefit.log_probabilities(theta * 10000, x)).all()


def test_fit_only_scaling_reproducibility_and_rare_event_gate(monkeypatch):
    val = np.arange(80, 120)
    ids = np.arange(120)
    split = DevelopmentSplit(tuple(ids[:80]), tuple(val))
    cache = toy_cache()
    labels = np.zeros(120, int)
    report = fit_predictor(ids, cache, cache, labels, split)
    assert report.support == (20, 20, 40) and len(report.candidate_nll) == 4
    assert sum(item[0] for item in report.reliability[0]) == 80
    assert report == fit_predictor(ids[::-1], cache[::-1], cache[::-1], labels, split)
    changed = cache.copy()
    changed[val, 0] = np.full(10, 0.1, dtype=np.float32)
    result = fit_predictor(ids, changed, cache, labels, split, entropy_only=True)
    normal = fit_predictor(ids, cache, cache, labels, split, entropy_only=True)
    assert result.predictor.scaler == normal.predictor.scaler
    np.testing.assert_array_equal(signed_targets(changed[:80], labels[:80]), signed_targets(cache[:80], labels[:80]))
    with pytest.raises(ValueError, match='Insufficient'):
        fit_predictor(ids, cache, cache, np.full(120, 9), split)
    with pytest.raises(ValueError, match='partition'):
        fit_predictor(ids, cache, cache, labels, DevelopmentSplit(tuple(ids[:81]), tuple(val)))
    original = benefit.minimize
    def fail(*args, **kwargs):
        answer = original(*args, **kwargs)
        answer.success = False
        return answer
    monkeypatch.setattr(benefit, 'minimize', fail)
    with pytest.raises(ValueError, match='failed to converge'):
        fit_predictor(ids, cache, cache, labels, split)


def test_budgets_random_and_invariant_to_extra_views(models):
    ids = np.arange(120)[::-1]
    cache = toy_cache()
    result = replay_chunk(cache, ids, *models)
    changed = cache.copy()
    changed[:, 1:] = np.roll(changed[:, 1:], 1, axis=2)
    other = replay_chunk(changed, ids, *models)
    assert all(np.array_equal(result.selections[key], other.selections[key]) for key in policy_keys())
    for budget in range(1, 6):
        rank = rank_mask(ids, np.zeros(120), budget)
        assert set(ids[rank]) == set(range(30 * (budget - 1)))
        masks = random_masks(ids, budget)
        assert (masks.sum(0) == budget - 1).all()
        assert (CHUNK + 4 * masks.sum(1) == budget * CHUNK).all()
    assert all(value == int(key[0]) * CHUNK for key, value in result.passes.items())
    assert result.ties['3_benefit']
    score = score_chunk(ids, cache, np.zeros(120, int), *models)
    assert score['policies']['1_fixed']['help_selected_rate'] is None
    for key, metrics in score['policies'].items():
        assert metrics['correct_q4'] - score['policies']['1_fixed']['correct_q4'] == metrics['help_q4'] - metrics['harm_q4']
        assert metrics['budget_deviation'] == 0
    assert rate(0, 0) is None
    permuted = replay_chunk(cache[::-1], ids[::-1], *models)
    assert all(np.array_equal(result.selections[key], permuted.selections[key][..., ::-1]) for key in policy_keys())
    with pytest.raises(ValueError):
        replay_chunk(cache[:-1], ids[:-1], *models)
    with pytest.raises(ValueError):
        replay_chunk(cache, np.zeros(120, int), *models)


def test_signed_and_help_only_disagree():
    ids = np.arange(120)
    events = np.array([[.55, .44], [.49, .01]])[ids % 2]
    assert set(ids[rank_mask(ids, events[:, 0], 3)]) == set(ids[::2])
    assert set(ids[rank_mask(ids, events[:, 0] - events[:, 1], 3)]) == set(ids[1::2])
    assert not rank_mask(ids, -np.arange(120), 3)[-1]


def test_oracle_and_paired_bootstrap_reference():
    assert oracle_correct(50, 10, 30, 120) == 30
    assert oracle_correct(50, 10, 30, 60) == 60
    x = np.zeros((2, 3, 2, 3), dtype=np.int64)
    x[0] = [4, 8, 12]
    result = paired_bootstrap(x, draws=300)
    rng = np.random.Generator(np.random.PCG64(20261211))
    samples = [sum(int(x[0, 0, 0, j]) for j in rng.integers(3, size=3)) / 3 * 100 / 480 for _ in range(300)]
    np.testing.assert_allclose(result['effects']['resnet20']['adjusted_ci97_5'], np.quantile(samples, [.0125, .9875]))
    assert result['effects']['resnet20']['mean_pp'] == pytest.approx(100 * 2 / 120)
    assert not result['joint_positive']


def test_secondary_groups_and_primary_shape(models):
    row = score_chunk(np.arange(120), toy_cache(), np.zeros(120, int), *models)
    scores = {ShardKey(a, s, c): [row] for a in ARCHITECTURES for s in SEEDS for c in CONDITIONS}
    assert primary_tensor(scores).shape == (2, 3, 45, 1)
    count = condition_counts([row])
    assert count['images'] == 120 and sum(count['calibration']['count']) == 120
    summary = secondary_summary(dict.fromkeys(scores, count))
    assert summary['resnet20']['all']['accuracy_pct']['1_fixed']['mean'] == 50
    assert summary['resnet20']['source']['benefit_minus_comparator_pp']['3_entropy']['mean'] == 0
    assert 'v1_other_severities' in summary['mobilenetv2-05']
