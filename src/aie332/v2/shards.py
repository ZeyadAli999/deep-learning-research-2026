"""Atomic condition shards, deterministic replay and independent seal verification."""

import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from numpy.typing import NDArray

from ..inference import create_view_cache
from ..provenance import atomic_write, canonical_json, digest, file_digest
from .benefit import Predictor, probabilities
from .design import ARCHITECTURES, CHUNK, CONDITIONS, SEEDS, TEST_SIZE, VERSION, V2_IDS_SHA, integer_vector
from .policies import Replay, policy_keys, replay_chunk


@dataclass(frozen=True, order=True)
class ShardKey:
    architecture: str
    seed: int
    condition: str

    def __post_init__(self):
        if self.architecture not in ARCHITECTURES or self.seed not in SEEDS or self.condition not in CONDITIONS:
            raise ValueError('Unregistered shard identity')

    @property
    def name(self) -> str:
        return f'{self.architecture}-{self.seed}--{self.condition}.npz'


@dataclass(frozen=True)
class ShardSpec:
    key: ShardKey
    lock_sha256: str
    image_sha256: str
    ids_sha256: str
    checkpoint_sha256: str
    predictor_sha256: str

    def __post_init__(self):
        for value in (self.lock_sha256, self.image_sha256, self.ids_sha256,
                      self.checkpoint_sha256, self.predictor_sha256):
            if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
                raise ValueError('Invalid shard provenance digest')


def predictor_digest(full: Predictor, entropy_only: Predictor) -> str:
    return digest({'full': asdict(full), 'entropy_only': asdict(entropy_only), 'version': VERSION})


def replay_arrays(rows: list[Replay]) -> dict[str, NDArray]:
    arrays = {'events': np.stack([row.events for row in rows])}
    for key in policy_keys():
        arrays[f'pred_{key}'] = np.stack([row.predictions[key] for row in rows])
        arrays[f'select_{key}'] = np.stack([row.selections[key] for row in rows])
        arrays[f'passes_{key}'] = np.array([row.passes[key] for row in rows], dtype=np.int64)
    return arrays


def checked_ids(spec: ShardSpec, ids: NDArray) -> NDArray:
    ids = integer_vector(ids, upper=10000)
    if (ids.size % CHUNK or (spec.ids_sha256 == V2_IDS_SHA and ids.size != TEST_SIZE)
            or digest(ids.tolist()) != spec.ids_sha256):
        raise ValueError('Shard ID order mismatch')
    return ids


def materialize(spec: ShardSpec, ids: NDArray, cache: NDArray, full: Predictor, reduced: Predictor) -> dict[str, NDArray]:
    ids = checked_ids(spec, ids)
    if cache.shape != (ids.size, 5, 10) or predictor_digest(full, reduced) != spec.predictor_sha256:
        raise ValueError('Cache shape or predictor digest mismatch')
    rows = [replay_chunk(cache[i:i + CHUNK], ids[i:i + CHUNK], full, reduced)
            for i in range(0, len(ids), CHUNK)]
    return replay_arrays(rows)


def header(spec: ShardSpec, size: int) -> NDArray:
    return np.frombuffer(canonical_json({'version': VERSION, 'spec': asdict(spec),
                                         'actual_forwards': size * 5}), dtype=np.uint8)


def write_shard(directory: Path, spec: ShardSpec, ids: NDArray, cache: NDArray,
                full: Predictor, reduced: Predictor) -> str:
    path = directory / spec.key.name
    if path.exists() or path.is_symlink():
        raise ValueError('Refusing to replace a completed condition shard')
    arrays = materialize(spec, ids, cache, full, reduced)
    payload = io.BytesIO()
    np.savez(payload, header=header(spec, len(ids)), ids=np.asarray(ids, dtype=np.int64), cache=cache, **arrays)
    atomic_write(path, payload.getbuffer())
    return file_digest(path)


def verify_shard(directory: Path, spec: ShardSpec, seal: str,
                 full: Predictor, reduced: Predictor) -> tuple[NDArray, NDArray]:
    path = directory / spec.key.name
    if path.is_symlink() or not path.is_file() or file_digest(path) != seal:
        raise ValueError(f'Missing or corrupt shard: {spec.key.name}')
    with np.load(path, allow_pickle=False) as record:
        ids, cache = checked_ids(spec, record['ids']), probabilities(record['cache'])
        if not np.array_equal(record['header'], header(spec, len(ids))):
            raise ValueError('Foreign shard lock or false cache cost')
        expected = materialize(spec, ids, cache, full, reduced)
        if len(record.files) != len(set(record.files)) or set(record.files) != {'ids', 'cache', 'header', *expected}:
            raise ValueError('Malformed prediction shard')
        for key, value in expected.items():
            stored = record[key]
            if stored.dtype != value.dtype or not np.array_equal(stored, value):
                raise ValueError(f'Sealed replay mismatch: {key}')
    return ids, cache


def run_condition(directory: Path, spec: ShardSpec, ids: NDArray, image_path: Path,
                  model: torch.nn.Module, stats: tuple, full: Predictor, reduced: Predictor, *,
                  device: str = 'cpu', batch_size: int = 128, previous_seal: str | None = None) -> tuple[str, int]:
    """One bounded condition. Verified recovery performs zero new model forwards."""
    ids = checked_ids(spec, ids)
    if predictor_digest(full, reduced) != spec.predictor_sha256:
        raise ValueError('Unexpected predictor before inference')
    if previous_seal is not None:
        verify_shard(directory, spec, previous_seal, full, reduced)
        return previous_seal, 0
    if (directory / spec.key.name).exists():
        raise ValueError('Existing shard requires its independently retained seal')
    if image_path.is_symlink() or file_digest(image_path) != spec.image_sha256:
        raise ValueError('Unexpected label-free image input')
    images = np.load(image_path, mmap_mode='r', allow_pickle=False)
    if images.shape != (len(ids), 32, 32, 3) or images.dtype != np.uint8 or batch_size < 1:
        raise ValueError('Invalid ordered condition pixels or batch size')
    cache = np.empty((len(ids), 5, 10), dtype=np.float32)
    forwards = 0
    for start in range(0, len(ids), batch_size):
        stop = min(start + batch_size, len(ids))
        batch = create_view_cache(model, np.array(images[start:stop], copy=True), ids[start:stop], stats,
                                  device=device, batch_size=batch_size)
        cache[start:stop] = batch.probabilities
        forwards += batch.actual_forwards
    if forwards != 5 * len(ids):
        raise ValueError('Actual forward count mismatch')
    return write_shard(directory, spec, ids, cache, full, reduced), forwards


def official_specs(lock_path: Path, lock_sha: str) -> tuple[dict[ShardKey, ShardSpec], dict]:
    """Expand an independently approved V2 target lock. This does not open input arrays."""
    if lock_path.is_symlink() or file_digest(lock_path) != lock_sha:
        raise ValueError('Evaluation lock digest mismatch')
    lock = json.loads(lock_path.read_bytes())
    keys = [ShardKey(a, s, c) for a in ARCHITECTURES for s in SEEDS for c in CONDITIONS]
    models = {f'{key.architecture}-{key.seed}' for key in keys}
    if (lock.get('version') != VERSION or lock.get('scope') != 'v2-locked-inference'
            or not lock.get('approval_reference') or not re.fullmatch('[0-9a-f]{40}', lock.get('source_sha', ''))
            or lock.get('ids_sha256') != V2_IDS_SHA or set(lock.get('images', {})) != set(CONDITIONS)
            or set(lock.get('models', {})) != models):
        raise ValueError('Incomplete official evaluation lock')
    return {key: ShardSpec(key, lock_sha, lock['images'][key.condition], V2_IDS_SHA,
                           lock['models'][f'{key.architecture}-{key.seed}']['checkpoint_sha256'],
                           lock['models'][f'{key.architecture}-{key.seed}']['predictor_sha256'])
            for key in keys}, lock


def verify_matrix(directory: Path, expected: Mapping[ShardKey, ShardSpec], seals: Mapping[ShardKey, str],
                  predictors: Mapping[tuple[str, int], tuple[Predictor, Predictor]]) -> NDArray:
    locks = {spec.lock_sha256 for spec in expected.values()}
    if (len(locks) != 1 or set(expected) != set(seals) or len(set(seals.values())) != len(seals)
            or {p.name for p in directory.iterdir() if p.suffix == '.npz'} != {k.name for k in expected}):
        raise ValueError('Missing, extra or duplicate condition seal')
    ordered_ids = None
    for key in sorted(expected):
        if key != expected[key].key:
            raise ValueError('Shard key differs from its specification')
        ids, _ = verify_shard(directory, expected[key], seals[key], *predictors[key.architecture, key.seed])
        if ordered_ids is not None and not np.array_equal(ids, ordered_ids):
            raise ValueError('Condition IDs differ')
        ordered_ids = ids
    return ordered_ids
