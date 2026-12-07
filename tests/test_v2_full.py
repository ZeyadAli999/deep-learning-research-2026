import importlib
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from aie332.data import TrainingSplit
from aie332.provenance import digest
from aie332.v2.design import LAMBDAS, SEEDS, VERSION
from aie332.v2.full import validate_approval
from aie332.v2.pilot import fit_mobile, mobile_config
from aie332.v2 import pilot_checks

SOURCE = 'a' * 40


def approval(seed):
    return dict(seed=seed, source_sha=SOURCE, version=VERSION, scope='v2-mobile-full-training',
                approval_reference='TASK 14', max_epochs=30, config_sha256=digest(mobile_config('full-training')))


@pytest.mark.parametrize('seed', SEEDS)
def test_full_training_scope(seed, tmp_path):
    record = approval(seed)
    validate_approval(record, SOURCE, seed, 30, False)
    validate_approval(record, SOURCE, seed, 30, True)
    for key, value in [('config_sha256', 'b' * 64), ('seed', 19), ('scope', 'v2-kaggle-train-only-pilot'),
                       ('source_sha', 'b' * 40), ('max_epochs', 2)]:
        with pytest.raises(ValueError, match='Unapproved'):
            validate_approval(record | {key: value}, SOURCE, seed, 30, False)
    with pytest.raises(ValueError, match='Unapproved'):
        validate_approval(record, SOURCE, seed, 31, False)
    with pytest.raises(ValueError, match='later epoch'):
        validate_approval(record, SOURCE, seed, 1, True)
    config = mobile_config('full-training')
    assert config['physical_batch'] == config['effective_batch'] == 128 and not config['amp']
    assert config['epochs'] == 30 and config['initial_lr'] == .1
    assert config != mobile_config('pilot')
    with pytest.raises(ValueError, match='training-only data and CUDA'):
        fit_mobile(np.zeros((2, 32, 32, 3), dtype=np.uint8), np.arange(2), TrainingSplit((0,), (1,)), tmp_path,
                   seed=seed, source_sha=SOURCE, input_sha='b' * 64, runtime_sha='c' * 64, until=30,
                   device=torch.device('cpu'), purpose='full-training', approval_sha='d' * 64)
    assert not list(tmp_path.iterdir())


def test_runtime_fails_closed_before_data_access(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot_checks, 'runtime', lambda: {'gpu': 'fixture'})
    monkeypatch.setattr(pilot_checks, 'numerical_profile', lambda profile: profile | {'scipy': '1.17.1'})
    fingerprint = digest({'gpu': 'fixture', 'scipy': '1.17.1'})
    asked = []
    def replay(path):
        asked.append(path)
        return {'array_digest': 'different fixture'}
    monkeypatch.setattr(pilot_checks, 'shard_bench', replay)
    with pytest.raises(ValueError, match='numerical runtime'):
        pilot_checks.qualify_cuda({'runtime_profile_sha256': 'hardware only'}, tmp_path)
    assert not asked
    with pytest.raises(ValueError, match='pinned Linux'):
        pilot_checks.qualify_cuda({'runtime_profile_sha256': fingerprint, 'replay_array_sha256': 'expected'}, tmp_path)
    assert asked == [tmp_path]


def test_epoch_and_predictor_evidence_gates(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    verifier = importlib.import_module('verify_v2_full')
    rows = [dict(epoch=i, seed=17, order_sha256=digest(i), lr=.1 * (1 + math.cos(math.pi * i / 30)) / 2,
                 train_accuracy=.80, train_loss=.55, validation_accuracy=.9 if i in (21, 28) else .85,
                 validation_loss=.61, training_seconds=1., validation_seconds=.5) for i in range(30)]
    assert verifier.verify_epochs(rows, 17)['epoch'] == 21
    with pytest.raises(ValueError, match='30 ordered epochs'):
        verifier.verify_epochs(rows[:-1], 17)
    with pytest.raises(ValueError, match='learning-rate'):
        verifier.verify_epochs([rows[0] | {'lr': .15}, *rows[1:]], 17)
    data = dict(candidate_nll=[.7, .6, .600000001, .8], candidate_status=[0] * 4,
                candidate_gradient_inf=[1e-9] * 4, candidate_iterations=[14, 12, 10, 6],
                support=[25, 30, 3430], event_brier=[.1, .09],
                reliability=[[(300, 30 * (i + .5), 1) for i in range(10)]] * 2)
    checked = verifier.candidate_rows(data, LAMBDAS[2])
    assert len(checked) == 4 and [i for i, row in enumerate(checked) if row['selected']] == [2]
    with pytest.raises(ValueError, match='Nonconverged'):
        verifier.candidate_rows(data | {'candidate_status': [0, 0, 1, 0]}, LAMBDAS[2])
    with pytest.raises(ValueError, match='benefit support'):
        verifier.candidate_rows(data | {'support': [19, 30, 3430]}, LAMBDAS[2])
    with pytest.raises(ValueError, match='benefit support'):
        verifier.candidate_rows(data | {'support': [25, 30, 3501]}, LAMBDAS[2])
    bad_bins = [[(300, 0, 1)] * 10, data['reliability'][1]]
    with pytest.raises(ValueError, match='Invalid development reliability'):
        verifier.candidate_rows(data | {'reliability': bad_bins}, LAMBDAS[2])


def test_candidate_export_is_aggregate_and_requires_complete_grid(monkeypatch):
    from aie332.v2.design import ARCHITECTURES

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    report = importlib.import_module('report_v2_fits')
    with pytest.raises(ValueError, match='all six'):
        report.diagnostic_rows({'status': 'partial', 'training': {'17': {}}})
    candidates = [dict(penalty=penalty, nll=.24, iterations=22, gradient_inf=1e-9,
                       status=0, selected=penalty == .1) for penalty in LAMBDAS]
    fit = dict(selected_lambda=.1, support=(42, 23, 3470), event_brier=(.12, .07), candidates=candidates,
               predictor_sha256='1' * 64, never_export='private coefficients')
    development = {f'{arch}-{seed}': dict(checkpoint_sha256='2' * 64,
                   diagnostics={variant: fit for variant in report.VARIANTS})
                   for arch in ARCHITECTURES for seed in SEEDS}
    rows = report.diagnostic_rows({'development': development})
    assert len(rows) == 48 and sum(row['selected'] for row in rows) == 12
    assert all(tuple(row) == report.FIELDS for row in rows)
    broken = development['resnet20-17']['diagnostics']
    broken['full'] = fit | {'candidates': candidates[:-1]}
    with pytest.raises(ValueError, match='Incomplete candidate grid'):
        report.diagnostic_rows({'development': development})


def test_training_progress_figure_has_explicit_scope(monkeypatch, tmp_path):
    pytest.importorskip('matplotlib')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    plot = importlib.import_module('plot_v2_training')
    rows = [dict(epoch=i, seed=17, train_accuracy=.4 + i / 100, train_loss=.8,
                 validation_accuracy=.4 + i / 120, validation_loss=.9) for i in range(30)]
    partial = {'status': 'partial', 'training': {'17': {'best': rows[-1], 'epochs': rows}}}
    with pytest.raises(ValueError, match='90 verified epochs'):
        plot.render(partial, tmp_path)
    plot.render(partial, tmp_path, progress=True)
    assert 'Training progress (1/3 seeds)' in (tmp_path / 'mobilenetv2-training-progress.svg').read_text(
        encoding='utf-8')
    assert sorted(path.suffix for path in tmp_path.iterdir()) == ['.pdf', '.svg']
    partial['training']['17']['best'] = rows[-2]
    with pytest.raises(ValueError, match='registered clean-validation'):
        plot.render(partial, tmp_path, progress=True)
