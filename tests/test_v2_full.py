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
                support=[25, 30, 3430], event_brier=[.1, .09], reliability=[[(300, 0, 0)] * 10] * 2)
    checked = verifier.candidate_rows(data, LAMBDAS[2])
    assert len(checked) == 4 and [i for i, row in enumerate(checked) if row['selected']] == [2]
    with pytest.raises(ValueError, match='Nonconverged'):
        verifier.candidate_rows(data | {'candidate_status': [0, 0, 1, 0]}, LAMBDAS[2])
    with pytest.raises(ValueError, match='benefit support'):
        verifier.candidate_rows(data | {'support': [19, 30, 3430]}, LAMBDAS[2])
