"""Study constants and label-free target ID selection."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..data import excluded_ids, locked_test_ids, read_duplicate_metadata
from ..provenance import digest

VERSION = 'aie332-v2/1'
ARCHITECTURES = ('resnet20', 'mobilenetv2-05')
SEEDS = (17, 41, 83)
CHUNK = 120
TEST_SIZE = 7200
BUDGETS = (1, 2, 3, 4, 5)
LAMBDAS = (0.0001, 0.001, 0.01, 0.1)
SCIPY_VERSION = '1.17.1'
FAMILIES = {
    'noise': ('gaussian_noise', 'shot_noise', 'impulse_noise'),
    'blur': ('defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur'),
    'weather': ('snow', 'frost', 'fog', 'brightness'),
    'digital': ('contrast', 'elastic_transform', 'pixelate', 'jpeg_compression'),
}
V1_TYPES = frozenset(('motion_blur', 'defocus_blur', 'pixelate', 'jpeg_compression'))
SOURCE_TYPES = frozenset(('gaussian_noise', 'shot_noise'))
CONDITIONS = tuple(f'{kind}-{severity}' for types in FAMILIES.values() for kind in types
                   for severity in range(1, 6))
PRIMARY = tuple(c for c in CONDITIONS if c.rsplit('-', 1)[0] not in V1_TYPES | SOURCE_TYPES)
V1_IDS_SHA = 'ae2dcd679ef58b1b178fbca37efad61bd5becb1170867fdae30331cfc5e3fb37'
V2_IDS_SHA = '0a0b403ceb4611ccce75020fbd088e9466fa37ddffd0fa3b204cdcb00050664c'
BLOBS = ('21a98d6c7f35171a232041d167d39e5e56c3230f', '995e6abd6ad555086d08f82d4a4e179725536e9e')


def integer_vector(values: NDArray, *, upper: int, unique: bool = True) -> NDArray[np.int64]:
    values = np.asarray(values)
    if (values.ndim != 1 or values.dtype.kind not in 'iu' or not values.size
            or (values < 0).any() or (values >= upper).any()
            or (unique and np.unique(values).size != values.size)):
        raise ValueError('Invalid integer IDs or classes')
    return values.astype(np.int64)


def hash_order(ids, domain: str) -> tuple[int, ...]:
    return tuple(sorted(map(int, ids), key=lambda i: (
        hashlib.sha256(f'aie332-v2-{domain}-v1:{i:05d}'.encode('ascii')).digest(), i)))


@dataclass(frozen=True)
class DevelopmentSplit:
    fit: tuple[int, ...]
    validate: tuple[int, ...]

    @property
    def sha256(self) -> str:
        return digest({'fit': self.fit, 'validate': self.validate, 'version': VERSION})


def development_split(ids: NDArray, labels: NDArray, *, fit_per_class: int = 350,
                      validation_per_class: int = 150) -> DevelopmentSplit:
    ids = integer_vector(ids, upper=50000)
    labels = integer_vector(labels, upper=10, unique=False)
    if ids.size != labels.size or min(fit_per_class, validation_per_class) < 1:
        raise ValueError('Invalid held-out development partition')
    fit, validate = [], []
    for cls in range(10):
        ordered = hash_order(ids[labels == cls], 'predictor-split')
        if len(ordered) != fit_per_class + validation_per_class:
            raise ValueError('Wrong held-out class count')
        fit.extend(ordered[:fit_per_class])
        validate.extend(ordered[fit_per_class:])
    return DevelopmentSplit(tuple(fit), tuple(validate))


def evaluation_ids(excluded: NDArray, previous: NDArray, *, total: int = 10000,
                   count: int = TEST_SIZE) -> tuple[int, ...]:
    if count <= 0 or count % CHUNK:
        raise ValueError('Expected complete evaluation chunks')
    excluded = set(integer_vector(excluded, upper=total))
    previous = set(integer_vector(previous, upper=total))
    if previous & excluded:
        raise ValueError('V1 manifest overlaps duplicate exclusions')
    eligible = set(range(total)) - excluded - previous
    if len(eligible) < count:
        raise ValueError('Insufficient unused IDs')
    return hash_order(eligible, 'test-order')[:count]


def official_id_manifest(cross: Path, within: Path) -> tuple[int, ...]:
    a, b = (read_duplicate_metadata(path, sha) for path, sha in zip((cross, within), BLOBS, strict=True))
    v1 = locked_test_ids(cross, within)
    if digest(v1) != V1_IDS_SHA:
        raise ValueError('V1 ID digest mismatch')
    excluded = excluded_ids(a, within_test=False) | excluded_ids(b, within_test=True)
    result = evaluation_ids(np.array(sorted(excluded)), np.array(v1))
    if len(excluded) != 329 or digest(result) != V2_IDS_SHA:
        raise ValueError('V2 ID digest mismatch')
    return result
