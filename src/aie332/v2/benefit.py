"""Frozen identity features and deterministic signed-benefit estimation."""

from dataclasses import dataclass

import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import logsumexp

from .design import LAMBDAS, SCIPY_VERSION, DevelopmentSplit, integer_vector


def probabilities(x: NDArray) -> NDArray[np.float32]:
    x = np.asarray(x)
    if (x.dtype != np.float32 or x.ndim < 2 or x.shape[-1] != 10 or x.size == 0
            or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any()
            or not np.allclose(x.sum(axis=-1, dtype=np.float64), 1, rtol=0, atol=1e-6)):
        raise ValueError('Invalid FP32 probability vectors')
    return x


def identity_features(identity: NDArray) -> NDArray[np.float64]:
    p = probabilities(identity).astype(np.float64)
    if p.ndim != 2:
        raise ValueError('Identity features accept one view only')
    logp = np.log(p, where=p > 0, out=np.zeros_like(p))
    top = np.sort(p, axis=1)[:, -2:]
    indicators = p.argmax(1)[:, None] == np.arange(9)
    return np.column_stack((-(p * logp).sum(1), top[:, 1], top[:, 1] - top[:, 0], indicators))


def prefix_classes(cache: NDArray) -> NDArray[np.uint8]:
    cache = probabilities(cache)
    if cache.ndim != 3 or cache.shape[1] != 5:
        raise ValueError('Expected exactly five ordered views')
    # Positive prefix lengths do not affect argmax. Accumulate the FP32 values in FP64.
    return np.cumsum(cache, axis=1, dtype=np.float64).argmax(axis=2).astype(np.uint8)


def signed_targets(cache: NDArray, labels: NDArray) -> NDArray[np.int8]:
    labels = integer_vector(labels, upper=10, unique=False)
    preds = prefix_classes(cache)
    if len(labels) != len(preds):
        raise ValueError('Cache and labels must align')
    return (preds[:, 4] == labels).astype(np.int8) - (preds[:, 0] == labels)


@dataclass(frozen=True)
class Scaler:
    center: tuple[float, ...]
    scale: tuple[float, ...]

    @classmethod
    def fit(cls, x: NDArray, continuous: int) -> 'Scaler':
        subset = x[:, :continuous]
        scale = subset.std(axis=0)
        return cls(tuple(map(float, subset.mean(axis=0))), tuple(map(float, np.where(scale > 0, scale, 1))))

    def transform(self, x: NDArray) -> NDArray:
        result = x.copy()
        result[:, :len(self.center)] = (x[:, :len(self.center)] - self.center) / self.scale
        return np.column_stack((result, np.ones(len(x))))


def log_probabilities(theta: NDArray, x: NDArray) -> NDArray:
    logits = np.column_stack((x @ theta.reshape(2, x.shape[1]).T, np.zeros(len(x))))
    return logits - logsumexp(logits, axis=1, keepdims=True)


def objective(theta: NDArray, x: NDArray, y: NDArray, penalty: float) -> tuple[float, NDArray]:
    logp = log_probabilities(theta, x)
    p = np.exp(logp)
    rows = np.arange(len(y))
    p[rows, y] -= 1
    weights = theta.reshape(2, x.shape[1]).copy()
    weights[:, -1] = 0
    value = -logp[rows, y].mean() + penalty * np.square(weights).sum() / 2
    gradient = (p[:, :2].T @ x) / len(y) + penalty * weights
    return float(value), gradient.ravel()


@dataclass(frozen=True)
class Predictor:
    scaler: Scaler
    theta: tuple[float, ...]
    penalty: float
    entropy_only: bool

    def __post_init__(self):
        n = 1 if self.entropy_only else 3
        if (self.penalty not in LAMBDAS or len(self.scaler.center) != n or len(self.scaler.scale) != n
                or len(self.theta) != (4 if self.entropy_only else 26)
                or not np.isfinite((*self.theta, *self.scaler.center, *self.scaler.scale)).all()
                or min(self.scaler.scale) <= 0):
            raise ValueError('Malformed frozen predictor')

    def event_probabilities(self, identity: NDArray) -> NDArray:
        x = identity_features(identity)
        if self.entropy_only:
            x = x[:, :1]
        return np.exp(log_probabilities(np.asarray(self.theta), self.scaler.transform(x)))


@dataclass(frozen=True)
class FitResult:
    predictor: Predictor
    candidate_nll: tuple[float, ...]
    support: tuple[int, int, int]
    event_brier: tuple[float, float]
    reliability: tuple[tuple[tuple[int, float, float], ...], ...]
    candidate_iterations: tuple[int, ...]
    candidate_gradient_inf: tuple[float, ...]
    candidate_status: tuple[int, ...]


def fit_predictor(ids: NDArray, clean: NDArray, noisy: NDArray, labels: NDArray,
                  split: DevelopmentSplit, *, entropy_only: bool = False) -> FitResult:
    """Fit from one clean and one noisy record per held-out training ID."""
    if scipy.__version__ != SCIPY_VERSION:
        raise RuntimeError(f'Expected scipy=={SCIPY_VERSION}')
    ids = integer_vector(ids, upper=50000)
    fit, val = set(split.fit), set(split.validate)
    if (not fit or not val or fit & val or fit | val != set(ids)
            or len(fit) != len(split.fit) or len(val) != len(split.validate)):
        raise ValueError('Development split must partition held-out IDs')
    labels = integer_vector(labels, upper=10, unique=False)
    targets = np.concatenate((signed_targets(clean, labels), signed_targets(noisy, labels)))
    x = identity_features(np.concatenate((clean[:, 0], noisy[:, 0])))
    if entropy_only:
        x = x[:, :1]
    positions = np.tile(ids, 2)
    fitting = np.isin(positions, split.fit)
    support = tuple(int(np.unique(positions[fitting & (targets == k)]).size) for k in (1, -1, 0))
    if min(support[:2]) < 20 or support[2] == 0:
        raise ValueError('Insufficient unique fit IDs with signed outcomes')
    y = np.where(targets == 1, 0, np.where(targets == -1, 1, 2))
    # Sort original IDs within the two view domains to fix reduction order.
    order = np.lexsort((positions, np.repeat((0, 1), len(ids))))
    training, validation = order[fitting[order]], order[~fitting[order]]
    scaler = Scaler.fit(x[training], 1 if entropy_only else 3)
    xfit, xval = scaler.transform(x[training]), scaler.transform(x[validation])
    candidates, losses = [], []
    iterations, gradients, statuses = [], [], []
    for penalty in LAMBDAS:
        result = minimize(objective, np.zeros(xfit.shape[1] * 2), args=(xfit, y[training], penalty),
                          jac=True, method='L-BFGS-B', options={'maxiter': 1000, 'gtol': 1e-8, 'ftol': 1e-12})
        if not result.success or not np.isfinite(result.x).all() or not np.isfinite(result.fun):
            raise ValueError(f'Benefit predictor failed to converge at lambda {penalty}')
        candidates.append(result.x)
        iterations.append(int(result.nit))
        gradients.append(float(np.abs(result.jac).max()))
        statuses.append(int(result.status))
        losses.append(float(-log_probabilities(result.x, xval)[np.arange(len(validation)), y[validation]].mean()))
    index = max(i for i, loss in enumerate(losses) if loss <= min(losses) + 1e-8)
    probability = np.exp(log_probabilities(candidates[index], xval))
    outcomes = y[validation, None] == np.arange(2)
    brier = np.square(probability[:, :2] - outcomes).mean(0)
    bins = np.minimum(np.searchsorted(np.linspace(0, 1, 11), probability[:, :2], side='right') - 1, 9)
    reliability = []
    for event in range(2):
        grouped = []
        for k in range(10):
            mask = bins[:, event] == k
            grouped.append((int(mask.sum()), float(probability[mask, event].sum()), float(outcomes[mask, event].sum())))
        reliability.append(tuple(grouped))
    predictor = Predictor(scaler, tuple(map(float, candidates[index])), LAMBDAS[index], entropy_only)
    return FitResult(predictor, tuple(losses), support, tuple(map(float, brier)), tuple(reliability),
                     tuple(iterations), tuple(gradients), tuple(statuses))
