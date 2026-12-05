"""Steward-only label join, chunk summaries and registered paired inference."""

from pathlib import Path
from typing import Iterator, Mapping

import numpy as np
from numpy.typing import NDArray

from ..provenance import file_digest
from .benefit import Predictor, signed_targets
from .design import ARCHITECTURES, BUDGETS, CHUNK, CONDITIONS, FAMILIES, PRIMARY, SEEDS, SOURCE_TYPES, V1_TYPES, integer_vector
from .policies import policy_keys, replay_chunk
from .shards import ShardKey, ShardSpec, verify_matrix, verify_shard


def oracle_correct(identity_correct: int, helpful: int, harmful: int, k: int) -> int:
    if min(identity_correct, helpful, harmful, k) < 0 or k > CHUNK or helpful + harmful > CHUNK:
        raise ValueError('Invalid oracle counts')
    return identity_correct + min(k, helpful) - max(0, k - (CHUNK - harmful))


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_chunk(ids: NDArray, cache: NDArray, labels: NDArray,
                full: Predictor, reduced: Predictor) -> dict:
    row = replay_chunk(cache, ids, full, reduced)
    target = signed_targets(cache, labels)
    base = row.predictions['1_fixed'] == labels
    rows = {}
    for key, predictions in row.predictions.items():
        correct = predictions == labels
        selected = row.selections[key]
        divisor = 1 if correct.ndim == 2 else 4
        helpful = int((correct & ~base).sum()) * divisor
        harmful = int((~correct & base).sum()) * divisor
        accurate = int(correct.sum()) * divisor
        size_selected = int(selected.sum()) * divisor
        if accurate - 4 * int(base.sum()) != helpful - harmful:
            raise RuntimeError('Flip identity failed')
        if key.endswith('_random'):
            multiplier = int(key[0]) - 1
            if (accurate != 4 * int(base.sum()) + multiplier * int(target.sum())
                    or helpful != multiplier * int((target > 0).sum())
                    or harmful != multiplier * int((target < 0).sum())):
                raise RuntimeError('Random expectation differs from four-mask average')
        elif not key.endswith('_fixed') and accurate - 4 * int(base.sum()) != 4 * int(target[selected].sum()):
            raise RuntimeError('Signed outcomes differ from allocated correctness')
        rows[key] = {'correct_q4': accurate, 'help_q4': helpful, 'harm_q4': harmful,
                     'selected_q4': size_selected, 'passes': row.passes[key],
                     'budget_deviation': row.passes[key] - CHUNK * int(key[0]),
                     'help_selected_rate': rate(helpful, size_selected),
                     'harm_selected_rate': rate(harmful, size_selected),
                     'tied_boundary': row.ties.get(key),
                     'negative_selected': int((selected & (row.events[:, 0] < row.events[:, 1])).sum())
                     if key.endswith('_benefit') else None}
    gain = row.events[:, 0] - row.events[:, 1]
    bins = np.clip(np.searchsorted(np.linspace(-1, 1, 11), gain, side='right') - 1, 0, 9)
    outcome = np.column_stack((target == 1, target == -1))
    return {'policies': rows, 'oracle_correct': {b: oracle_correct(int(base.sum()), int(outcome[:, 0].sum()),
             int(outcome[:, 1].sum()), 30 * (b - 1)) for b in BUDGETS},
            'calibration': {'count': np.bincount(bins, minlength=10).tolist(),
                            'score_sum': np.bincount(bins, gain, minlength=10).tolist(),
                            'outcome_sum': np.bincount(bins, target, minlength=10).tolist(),
                            'event_count': outcome.sum(0).tolist(),
                            'brier_sum': np.square(row.events[:, :2] - outcome).sum(0).tolist()}}


def steward_score(directory: Path, expected: Mapping[ShardKey, ShardSpec], seals: Mapping[ShardKey, str],
                  predictors: Mapping[tuple[str, int], tuple[Predictor, Predictor]],
                  label_path: Path, label_sha256: str) -> Iterator[tuple[ShardKey, list[dict]]]:
    ids = verify_matrix(directory, expected, seals, predictors)
    # The first access to the label path occurs only after the complete verification pass.
    if label_path.is_symlink() or file_digest(label_path) != label_sha256:
        raise ValueError('Unverified steward label file')
    with np.load(label_path, allow_pickle=False) as records:
        label_ids = integer_vector(records['ids'], upper=10000)
        labels = integer_vector(records['labels'], upper=10, unique=False)
    if not np.array_equal(ids, label_ids) or labels.shape != ids.shape:
        raise ValueError('Steward labels are not in the sealed ID order')
    for key in sorted(expected):
        full, reduced = predictors[key.architecture, key.seed]
        _, cache = verify_shard(directory, expected[key], seals[key], full, reduced)
        yield key, [score_chunk(ids[i:i + CHUNK], cache[i:i + CHUNK], labels[i:i + CHUNK], full, reduced)
                    for i in range(0, len(ids), CHUNK)]


def primary_tensor(scores: Mapping[ShardKey, list[dict]]) -> NDArray:
    """Exact quarter-unit counts, ordered backbone × seed × new condition × chunk."""
    return np.array([[[[row['policies']['3_benefit']['correct_q4'] - row['policies']['3_entropy']['correct_q4']
                        for row in scores[ShardKey(a, s, c)]] for c in PRIMARY] for s in SEEDS]
                     for a in ARCHITECTURES], dtype=np.int64)


def paired_bootstrap(differences_q4: NDArray, *, draws: int = 10000) -> dict:
    x = np.asarray(differences_q4)
    if (x.ndim != 4 or x.shape[:2] != (2, 3) or not x.shape[2] or not x.shape[3]
            or x.dtype.kind != 'i' or not np.logical_and(x >= -4 * CHUNK, x <= 4 * CHUNK).all()
            or draws < 1):
        raise ValueError('Invalid paired architecture/seed/condition/chunk counts')
    chunks = x.shape[-1]
    rng = np.random.Generator(np.random.PCG64(20261211))
    indices = rng.integers(chunks, size=(draws, chunks))
    factor = 100 / (4 * CHUNK)
    seed_effects = x.mean(axis=(2, 3)) * factor
    chunk_means = x.mean(axis=(1, 2)) * factor
    samples = chunk_means[:, indices].mean(axis=2)
    ordinary = np.quantile(samples, [0.025, 0.975], axis=1, method='linear')
    adjusted = np.quantile(samples, [0.0125, 0.9875], axis=1, method='linear')
    effects = {arch: {'seed_pp': seed_effects[i].tolist(), 'mean_pp': float(seed_effects[i].mean()),
                     'sample_sd_pp': float(seed_effects[i].std(ddof=1)), 'ci95': ordinary[:, i].tolist(),
                     'adjusted_ci97_5': adjusted[:, i].tolist(), 'positive': bool(adjusted[0, i] > 0)}
               for i, arch in enumerate(ARCHITECTURES)}
    return {'effects': effects, 'joint_positive': all(e['positive'] for e in effects.values())}


def condition_counts(chunks: list[dict]) -> dict:
    fields = ('correct_q4', 'help_q4', 'harm_q4', 'selected_q4', 'passes')
    policies = {key: {field: sum(row['policies'][key][field] for row in chunks) for field in fields}
                for key in policy_keys()}
    for key, count in policies.items():
        cells = [row['policies'][key] for row in chunks]
        count['tied_chunks'] = sum(cell['tied_boundary'] is True for cell in cells)
        count['negative_selected'] = sum(cell['negative_selected'] or 0 for cell in cells)
    calibration = {key: np.sum([row['calibration'][key] for row in chunks], axis=0).tolist()
                   for key in ('count', 'score_sum', 'outcome_sum', 'event_count', 'brier_sum')}
    return {'images': CHUNK * len(chunks), 'policies': policies, 'calibration': calibration,
            'oracle_correct': {b: sum(row['oracle_correct'][b] for row in chunks) for b in BUDGETS}}


def secondary_summary(counts: Mapping[ShardKey, dict]) -> dict:
    by_family = {family: tuple(c for c in CONDITIONS if c.rsplit('-', 1)[0] in types)
                 for family, types in FAMILIES.items()}
    v1 = tuple(c for c in CONDITIONS if c.rsplit('-', 1)[0] in V1_TYPES)
    groups = {'all': CONDITIONS, 'new': PRIMARY, 'source': tuple(c for c in CONDITIONS if c.rsplit('-', 1)[0]
              in SOURCE_TYPES), 'v1_types': v1, 'v1_severities': tuple(c for c in v1 if c.endswith(('-2', '-4'))),
              'v1_other_severities': tuple(c for c in v1 if not c.endswith(('-2', '-4'))), **by_family}
    output = {}
    for arch in ARCHITECTURES:
        output[arch] = {}
        for name, conditions in groups.items():
            items = [[counts[ShardKey(arch, s, c)] for c in conditions] for s in SEEDS]
            scores = {key: np.array([np.mean([100 * cell['policies'][key]['correct_q4'] / (4 * cell['images'])
                      for cell in cells]) for cells in items]) for key in policy_keys()}
            contrasts = {f'{b}_{method}': scores[f'{b}_benefit'] - scores[f'{b}_{method}']
                         for b in (2, 3, 4) for method in ('entropy', 'fixed', 'random', 'confidence', 'margin',
                                                           *(('help_only', 'entropy_only') if b == 3 else ())) }
            def describe(values: NDArray) -> dict:
                return {'seed': values.tolist(), 'mean': float(values.mean()), 'sample_sd': float(values.std(ddof=1))}
            output[arch][name] = {'accuracy_pct': {k: describe(v) for k, v in scores.items()},
                                  'benefit_minus_comparator_pp': {k: describe(v) for k, v in contrasts.items()},
                                  'mean_budget2_to4_pp': {method: describe(np.mean([contrasts[f'{b}_{method}']
                                                            for b in (2, 3, 4)], axis=0))
                                                          for method in ('entropy', 'fixed', 'random', 'confidence', 'margin')}}
    return output
