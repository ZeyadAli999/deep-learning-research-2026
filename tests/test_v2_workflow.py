from dataclasses import replace

import numpy as np
import pytest
import torch

from aie332.data import TrainingSplit, corruption_rows, extract_allowed
from aie332.provenance import digest, file_digest
from aie332.v2 import analysis
from aie332.v2.analysis import steward_score
from aie332.v2.benefit import Predictor, Scaler
from aie332.v2.design import ARCHITECTURES, CHUNK, CONDITIONS, PRIMARY, SEEDS
from aie332.v2.pilot import fit_mobile, main as pilot_main, validate_stage
from aie332.v2.pilot_checks import compare_recovery, shard_bench
from aie332.v2.shards import ShardKey, ShardSpec, predictor_digest, run_condition, verify_matrix, verify_shard, write_shard


@pytest.fixture
def shard(tmp_path):
    ids = np.arange(120)
    full = Predictor(Scaler((0., 0., 0.), (1., 1., 1.)), (0.,) * 26, 0.001, False)
    reduced = Predictor(Scaler((0.,), (1.,)), (0.,) * 4, 0.001, True)
    path = tmp_path / 'images.npy'
    np.save(path, np.random.default_rng(7).integers(0, 256, (120, 32, 32, 3), dtype=np.uint8))
    key = ShardKey('resnet20', 17, 'glass_blur-1')
    spec = ShardSpec(key, '1' * 64, file_digest(path), digest(ids.tolist()), '2' * 64,
                     predictor_digest(full, reduced))
    class Counter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.count = 0

        def forward(self, inputs):
            self.count += len(inputs)
            return inputs.mean((1, 2, 3))[:, None] * torch.arange(10, device=inputs.device)

    folder = tmp_path / 'job'
    model = Counter()
    stats = ((0., 0., 0.), (1., 1., 1.))
    seal, calls = run_condition(folder, spec, ids, path, model, stats, full, reduced, batch_size=32)
    assert calls == model.count == 600
    return folder, spec, ids, path, model, stats, full, reduced, seal


def test_recovery_and_all_seals_before_labels(shard, tmp_path, monkeypatch):
    folder, spec, ids, path, model, stats, full, reduced, seal = shard
    assert run_condition(folder, spec, ids, path, model, stats, full, reduced, previous_seal=seal) == (seal, 0)
    assert model.count == 600 and not model.training
    with pytest.raises(ValueError, match='requires its independently'):
        run_condition(folder, spec, ids, path, model, stats, full, reduced)
    labels = tmp_path / 'forbidden-labels.npz'
    np.savez(labels, ids=ids, labels=np.zeros(120, int))
    label_sha = file_digest(labels)
    mapping = {('resnet20', 17): (full, reduced)}
    real_digest = analysis.file_digest
    touched = []
    def watch(path):
        touched.append(path)
        return real_digest(path)
    monkeypatch.setattr(analysis, 'file_digest', watch)
    with pytest.raises(ValueError, match='seal'):
        list(steward_score(folder, {spec.key: spec}, {}, mapping, labels, label_sha))
    assert touched == []
    scored = list(steward_score(folder, {spec.key: spec}, {spec.key: seal}, mapping, labels, label_sha))
    assert len(scored) == 1 and len(scored[0][1][0]['policies']) == 22 and touched == [labels]


def test_foreign_duplicate_extra_and_rehashed_passes(shard):
    folder, spec, _, _, _, _, full, reduced, seal = shard
    path = folder / spec.key.name
    with pytest.raises(ValueError, match='Foreign'):
        verify_shard(folder, replace(spec, lock_sha256='f' * 64), seal, full, reduced)
    with pytest.raises(ValueError, match='corrupt'):
        verify_shard(folder, spec, '0' * 64, full, reduced)
    other_key = replace(spec.key, condition='glass_blur-2')
    models = {('resnet20', 17): (full, reduced)}
    with pytest.raises(ValueError, match='duplicate'):
        verify_matrix(folder, {spec.key: spec, other_key: replace(spec, key=other_key)},
                      {spec.key: seal, other_key: seal}, models)
    (folder / 'extra.npz').touch()
    with pytest.raises(ValueError, match='extra'):
        verify_matrix(folder, {spec.key: spec}, {spec.key: seal}, models)
    (folder / 'extra.npz').unlink()
    with np.load(path, allow_pickle=False) as rec:
        payload = dict(rec)
    payload['passes_3_benefit'][0] += 1
    np.savez(path, **payload)
    with pytest.raises(ValueError, match='passes_3_benefit'):
        verify_shard(folder, spec, file_digest(path), full, reduced)


def test_last_corrupt_seal_blocks_any_label_access(shard, tmp_path, monkeypatch):
    folder, spec, ids, _, _, _, full, reduced, seal = shard
    with np.load(folder / spec.key.name, allow_pickle=False) as archive:
        cache = archive['cache'].copy()
    last_key = replace(spec.key, condition='glass_blur-5')
    last_spec = replace(spec, key=last_key)
    last_digest = write_shard(folder, last_spec, ids, cache, full, reduced)
    last_path = folder / last_key.name
    last_path.write_bytes(last_path.read_bytes() + b'damaged')
    labels = tmp_path / 'unopened-steward-labels.npz'
    labels.touch()

    def forbidden_label_read(_):
        pytest.fail('Labels cannot be touched before the complete matrix passes verification')

    monkeypatch.setattr(analysis, 'file_digest', forbidden_label_read)
    with pytest.raises(ValueError, match='corrupt'):
        list(steward_score(folder, {spec.key: spec, last_key: last_spec}, {spec.key: seal, last_key: last_digest},
                           {('resnet20', 17): (full, reduced)}, labels, '0' * 64))


def test_registered_primary_matrix_keeps_pairing_and_excludes_nonprimary_types():
    rng = np.random.default_rng(309)
    synthetic = rng.integers(-16, 17, size=(2, 3, 75, 60)) * 4
    scores = {ShardKey(arch, seed, condition): [
        {'policies': {'3_benefit': {'correct_q4': 240 + int(delta)}, '3_entropy': {'correct_q4': 240}}}
        for delta in synthetic[a, s, c]]
        for a, arch in enumerate(ARCHITECTURES) for s, seed in enumerate(SEEDS)
        for c, condition in enumerate(CONDITIONS)}
    primary = analysis.primary_tensor(scores)
    registered = np.array([c for c, condition in enumerate(CONDITIONS) if condition in PRIMARY])
    expected = synthetic[:, :, registered, :]
    np.testing.assert_array_equal(primary, expected)
    assert len(scores) == 450 and primary.shape == (2, 3, 45, 60)
    draws = 64
    bootstrapped = analysis.paired_bootstrap(primary, draws=draws)
    generator = np.random.Generator(np.random.PCG64(20261211))
    positions = generator.integers(60, size=(draws, 60))
    percent = 100 / (4 * CHUNK * 45 * 60)
    for index, arch in enumerate(ARCHITECTURES):
        result = bootstrapped['effects'][arch]
        seed_effects = expected[index].sum(axis=(1, 2)) * percent
        repeated = [expected[index][:, :, row].sum() * percent / 3 for row in positions]
        np.testing.assert_allclose(result['seed_pp'], seed_effects, atol=1e-12)
        np.testing.assert_allclose(result['adjusted_ci97_5'], np.quantile(repeated, [.0125, .9875]), atol=1e-12)


def test_resume_training_matches_uninterrupted_and_rejects_foreign_identity(tmp_path):
    images = np.random.default_rng(10).integers(0, 256, (8, 32, 32, 3), dtype=np.uint8)
    labels = np.arange(8)
    split = TrainingSplit(tuple(range(6)), (6, 7))
    options = dict(seed=17, source_sha='a' * 40, input_sha='b' * 64, runtime_sha='c' * 64,
                   approval_sha='d' * 64, purpose='synthetic', device=torch.device('cpu'))
    restart = tmp_path / 'restart'
    fit_mobile(images, labels, split, restart, until=1, **options)
    sha = file_digest(restart / 'last.ckpt')
    with pytest.raises(ValueError, match='provenance'):
        fit_mobile(images, labels, split, restart, until=2, resume_sha=sha,
                   **(options | {'runtime_sha': 'f' * 64}))
    continued = fit_mobile(images, labels, split, restart, until=2, resume_sha=sha, **options)
    reference = fit_mobile(images, labels, split, tmp_path / 'reference', until=2, **options)
    def eq(a, b):
        if isinstance(a, torch.Tensor):
            return torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
        return a == b
    for key in ('model', 'optimizer', 'scheduler', 'rng', 'best_model', 'best_epoch'):
        assert eq(continued[key], reference[key]), key
    relevant = lambda rows: [{k: v for k, v in row.items() if not k.endswith('_seconds')} for row in rows]
    assert relevant(continued['history']) == relevant(reference['history'])
    report = compare_recovery(continued, reference)
    assert max(report['max_absolute_difference'].values()) == 0
    continued['rng']['torch'][0] ^= 1
    with pytest.raises(AssertionError, match='rng'):
        compare_recovery(continued, reference)


def test_bounded_modes_and_representative_shard(tmp_path):
    validate_stage('start', 1, None, None)
    validate_stage('resume', 2, 'checkpoint', 'runtime')
    validate_stage('reference', 2, None, 'runtime')
    for args in (('start', 2, None, None), ('reference', 2, 'checkpoint', 'runtime'),
                 ('resume', 2, 'checkpoint', None)):
        with pytest.raises(ValueError):
            validate_stage(*args)
    evidence = shard_bench(tmp_path, size=120)
    assert evidence['event_bytes'] == 120 * 3 * 8 and evidence['probability_bytes'] == 120 * 5 * 10 * 4
    assert evidence['archive_bytes'] > evidence['mask_bytes'] + evidence['probability_bytes']


def test_train_only_cli_has_no_target_option(monkeypatch, tmp_path):
    fake = str(tmp_path / 'never-opened')
    monkeypatch.setattr('sys.argv', ['pilot', '--approval', fake, '--approval-sha', 'a'*64,
                                    '--bundle', fake, '--output', fake, '--resnet-start', fake,
                                    '--until', '1', '--targets', fake])
    with pytest.raises(SystemExit, match='2'):
        pilot_main()


def test_archive_guards_and_severity_offsets(tmp_path):
    import io
    import tarfile
    path = tmp_path / 'fixture.tar'
    def make(members):
        with tarfile.open(path, 'w') as archive:
            for name, kind in members:
                info = tarfile.TarInfo(name)
                info.type = kind
                info.size = 1 if kind == tarfile.REGTYPE else 0
                archive.addfile(info, io.BytesIO(b'x') if info.size else None)
    output = tmp_path / 'extract'
    make([('standard.npy', tarfile.REGTYPE), ('aux.npy', tarfile.REGTYPE)])
    extract_allowed(path, output, {'standard.npy': 1}, sha256=file_digest(path), skipped_members={'aux.npy': 1})
    assert (output / 'standard.npy').read_bytes() == b'x' and not (output / 'aux.npy').exists()
    for name, kind in (('../escape', tarfile.REGTYPE), ('aux.npy', tarfile.SYMTYPE)):
        make([('standard.npy', tarfile.REGTYPE), (name, kind)])
        with pytest.raises(ValueError):
            extract_allowed(path, tmp_path / 'reject', {'standard.npy': 1},
                            sha256=file_digest(path), skipped_members={'aux.npy': 1})
    assert corruption_rows(np.array([3, 9]), 5, test_count=10).tolist() == [43, 49]
