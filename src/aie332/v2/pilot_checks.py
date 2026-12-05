"""Numerical profile and recovery checks for the bounded Kaggle pilot."""

import hashlib
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from ..preflight import ATOL, RTOL, runtime, runtime_profile_sha256
from ..provenance import digest, file_digest
from .benefit import Predictor, Scaler
from .design import SCIPY_VERSION
from .shards import ShardKey, ShardSpec, predictor_digest, verify_shard, write_shard

THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS')


def numerical_profile(hardware: dict) -> dict:
    if scipy.__version__ != SCIPY_VERSION or any(os.environ.get(name) != '1' for name in THREAD_ENV):
        raise ValueError('Unexpected SciPy version or numerical thread controls')
    # Touch both BLAS paths before taking their inventory.
    scipy.linalg.blas.dgemm(1.0, np.eye(2), np.eye(2))
    with threadpool_limits(limits=1):
        libraries = [{key: entry.get(key) for key in ('user_api', 'internal_api', 'version', 'prefix',
                      'architecture', 'threading_layer', 'num_threads')} for entry in threadpool_info()]
        if not any(lib['user_api'] == 'blas' for lib in libraries) or any(lib['num_threads'] != 1 for lib in libraries):
            raise ValueError('Numerical runtime is not single-threaded')
    return hardware | {'scipy': scipy.__version__, 'thread_env': {name: os.environ[name] for name in THREAD_ENV},
                       'libraries': sorted(libraries, key=lambda lib: str(sorted(lib.items())))}


def qualify_cuda(approval: dict, workspace: Path) -> tuple[dict, str, dict]:
    profile = numerical_profile(runtime())
    fingerprint = runtime_profile_sha256(profile)
    if fingerprint != approval.get('runtime_profile_sha256'):
        raise ValueError(f'Unexpected full numerical runtime: {fingerprint}')
    replay = shard_bench(workspace)
    if replay['array_digest'] != approval.get('replay_array_sha256'):
        raise ValueError('Runtime does not reproduce the pinned Linux numerical replay')
    return profile, fingerprint, replay


def compare_recovery(resumed: dict, reference: dict) -> dict:
    """Compare all persisted state, excluding the three timing diagnostics."""
    differences = {}

    def check(actual, expected, location: str) -> float:
        if isinstance(expected, torch.Tensor):
            if not isinstance(actual, torch.Tensor):
                raise ValueError(f'Recovery type mismatch at {location}')
            actual, expected = actual.detach().cpu(), expected.detach().cpu()
            floating = expected.is_floating_point()
            torch.testing.assert_close(actual, expected, atol=ATOL if floating else 0, rtol=RTOL if floating else 0,
                                       msg=lambda message: f'{location}: {message}')
            return (actual.double() - expected.double()).abs().max().item() if floating and expected.numel() else 0.
        if type(actual) is not type(expected):
            raise ValueError(f'Recovery type mismatch at {location}')
        if isinstance(expected, dict):
            if actual.keys() != expected.keys():
                raise ValueError(f'Recovery fields differ at {location}')
            return max((check(actual[key], item, f'{location}.{key}') for key, item in expected.items()), default=0.)
        if isinstance(expected, (list, tuple)):
            return max((check(a, b, f'{location}[{i}]') for i, (a, b) in
                        enumerate(zip(actual, expected, strict=True))), default=0.)
        if isinstance(expected, float):
            if not np.isclose(actual, expected, atol=ATOL, rtol=RTOL):
                raise ValueError(f'Recovery scalar mismatch at {location}')
            return abs(actual - expected)
        if actual != expected:
            raise ValueError(f'Recovery state mismatch at {location}')
        return 0.

    if resumed.get('next_epoch') != 2 or reference.get('next_epoch') != 2 or resumed.keys() != reference.keys():
        raise ValueError('Expected two complete, comparable pilot states')
    for field in reference:
        actual, expected = resumed[field], reference[field]
        if field == 'history':
            def non_timing(rows):
                return [{k: v for k, v in row.items()
                         if k not in {'training_seconds', 'validation_seconds', 'wall_seconds'}} for row in rows]
            if len(actual) != 2 or len(expected) != 2 or [r['epoch'] for r in actual] != [0, 1]:
                raise ValueError('Incomplete recovery history')
            actual, expected = non_timing(actual), non_timing(expected)
        differences[field] = check(actual, expected, field)
    return {'atol': ATOL, 'rtol': RTOL, 'max_absolute_difference': differences,
            'epoch_order_digests': [row['order_sha256'] for row in resumed['history']]}


def shard_bench(output: Path, *, size: int = 7200) -> dict:
    """Exercise a full-width V2 condition using generated probabilities only."""
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(425))
    values = rng.random((size, 5, 10), dtype=np.float32)
    values /= values.sum(axis=-1, keepdims=True)
    ids = np.arange(size, dtype=np.int64)
    full = Predictor(Scaler((0., 0., 0.), (1., 1., 1.)), tuple(np.linspace(-1, 1, 26)), .01, False)
    reduced = Predictor(Scaler((0.,), (1.,)), (1., 1., -1., -1.), .01, True)
    spec = ShardSpec(ShardKey('mobilenetv2-05', 17, 'glass_blur-1'), '1' * 64, '2' * 64,
                     digest(ids.tolist()), '3' * 64, predictor_digest(full, reduced))
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        directory = Path(temporary)
        begin = time.perf_counter()
        seal = write_shard(directory, spec, ids, values, full, reduced)
        write_seconds = time.perf_counter() - begin
        begin = time.perf_counter()
        verify_shard(directory, spec, seal, full, reduced)
        verify_seconds = time.perf_counter() - begin
        path = directory / spec.key.name
        with np.load(path, allow_pickle=False) as record:
            hashes = {key: hashlib.sha256(record[key].tobytes()).hexdigest() for key in record.files}
            sizes = {key: record[key].nbytes for key in record.files}
        return {'synthetic_rows': size, 'verified_sha256': file_digest(path), 'array_digest': digest(hashes),
                'archive_bytes': path.stat().st_size, 'probability_bytes': sizes['cache'],
                'event_bytes': sizes['events'], 'mask_bytes': sum(n for k, n in sizes.items() if k.startswith('select_')),
                'prediction_bytes': sum(n for k, n in sizes.items() if k.startswith('pred_')),
                'write_seconds': write_seconds, 'verify_seconds': verify_seconds}
