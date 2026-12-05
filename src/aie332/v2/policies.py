"""Label-free replay and exact budget allocation over shared views."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .benefit import Predictor, identity_features, prefix_classes
from .design import BUDGETS, CHUNK, hash_order, integer_vector

RANKS = ('entropy', 'confidence', 'margin', 'benefit')
ABLATIONS = ('help_only', 'entropy_only')


def policy_keys() -> tuple[str, ...]:
    return tuple(f'{b}_{name}' for b in BUDGETS for name in (
        ('fixed',) if b in (1, 5) else ('fixed', 'random', *RANKS, *(ABLATIONS if b == 3 else ()))))


def random_masks(ids: NDArray, budget: int) -> NDArray[np.bool_]:
    ids = integer_vector(ids, upper=10000)
    if len(ids) != CHUNK or budget not in BUDGETS:
        raise ValueError('Expected a complete chunk and a registered budget')
    ranks = {image_id: rank for rank, image_id in enumerate(hash_order(ids, 'random-mask'))}
    positions = np.array([ranks[i] for i in ids])
    masks = (positions - np.arange(0, CHUNK, 30)[:, None]) % CHUNK < 30 * (budget - 1)
    if not ((masks.sum(1) == 30 * (budget - 1)).all() and (masks.sum(0) == budget - 1).all()):
        raise RuntimeError('Random-mask cardinality invariant failed')
    return masks


def rank_mask(ids: NDArray, scores: NDArray, budget: int) -> NDArray[np.bool_]:
    ids = integer_vector(ids, upper=10000)
    scores = np.asarray(scores, dtype=np.float64)
    if len(ids) != CHUNK or scores.shape != ids.shape or not np.isfinite(scores).all() or budget not in BUDGETS:
        raise ValueError('Invalid ranked chunk or budget')
    mask = np.zeros(CHUNK, dtype=bool)
    mask[np.lexsort((ids, -scores))[:30 * (budget - 1)]] = True
    return mask


def ranking_scores(identity: NDArray, full: Predictor, entropy_only: Predictor) -> tuple[dict[str, NDArray], NDArray]:
    if full.entropy_only or not entropy_only.entropy_only:
        raise ValueError('Wrong predictor variant')
    features = identity_features(identity)
    events = full.event_probabilities(identity)
    reduced = entropy_only.event_probabilities(identity)
    return dict(zip((*RANKS, *ABLATIONS), (features[:, 0], -features[:, 1], -features[:, 2],
                    events[:, 0] - events[:, 1], events[:, 0], reduced[:, 0] - reduced[:, 1]), strict=True)), events


@dataclass(frozen=True)
class Replay:
    predictions: dict[str, NDArray]
    selections: dict[str, NDArray]
    passes: dict[str, int]
    ties: dict[str, bool]
    events: NDArray


def replay_chunk(cache: NDArray, ids: NDArray, full: Predictor, entropy_only: Predictor) -> Replay:
    classes = prefix_classes(cache)
    ids = integer_vector(ids, upper=10000)
    if len(classes) != CHUNK or len(ids) != CHUNK:
        raise ValueError('Expected complete aligned chunk')
    ranks, events = ranking_scores(cache[:, 0], full, entropy_only)
    identity, upgraded = classes[:, 0], classes[:, 4]
    predictions, selections, passes, ties = {}, {}, {}, {}
    for key in policy_keys():
        budget, policy = int(key[0]), key[2:]
        if policy == 'fixed':
            selections[key] = np.full(CHUNK, budget > 1)
            predictions[key] = classes[:, budget - 1]
            passes[key] = len(ids) * budget
        elif policy == 'random':
            selections[key] = random_masks(ids, budget)
            predictions[key] = np.where(selections[key], upgraded, identity)
            measured = CHUNK + 4 * selections[key].sum(1)
            if not (measured == CHUNK * budget).all():
                raise RuntimeError('Random masks exceed the quota')
            passes[key] = int(measured[0])
        else:
            selections[key] = rank_mask(ids, ranks[policy], budget)
            predictions[key] = np.where(selections[key], upgraded, identity)
            passes[key] = CHUNK + 4 * int(selections[key].sum())
            ties[key] = bool(ranks[policy][selections[key]].min() == ranks[policy][~selections[key]].max())
        if passes[key] != CHUNK * budget:
            raise RuntimeError('Logical budget invariant failed')
    return Replay(predictions, selections, passes, ties, events)
