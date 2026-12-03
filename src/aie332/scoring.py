"""Steward-only label join and paired analysis of sealed predictions."""

import numpy as np

from .inference import CHUNK_SIZE, POLICIES

_RANDOM = POLICIES.index("random")
_COMPLEMENT = POLICIES.index("random_complement")


def _aligned_labels(result, label_ids, labels):
    label_ids, labels = np.asarray(label_ids), np.asarray(labels)
    if (labels.shape != result.ids.shape or not np.array_equal(label_ids, result.ids)
            or labels.dtype.kind not in "iu" or np.any((labels < 0) | (labels >= 10))):
        raise ValueError("Steward labels must match the exact sealed image order")
    return labels


def policy_metrics(result, label_ids, labels):
    labels = _aligned_labels(result, label_ids, labels)
    correct = result.predictions == labels
    baseline = correct[0]
    ranks = np.lexsort((result.ids, result.entropy))
    quartiles = np.array_split(ranks, 4)
    summaries = {}
    for index, name in enumerate(POLICIES):
        found = correct[index]
        harmful = baseline & ~found
        helpful = ~baseline & found
        selected = result.selected[index]
        cost = float(result.logical_passes[index].mean())
        data = {
            "accuracy": float(found.mean()), "error": float((~found).mean()),
            "passes": cost, "signed_deviation": cost - 3, "absolute_deviation": abs(cost - 3),
            "harmful_flip_rate": float(harmful.mean()), "helpful_flip_rate": float(helpful.mean()),
            "selected_rate": float(selected.mean()),
            "harmful_flips_on_selected": int((selected & harmful).sum()),
            "helpful_flips_on_selected": int((selected & helpful).sum()),
            "unselected_error_by_entropy_quartile": [],
        }
        for quartile in quartiles:
            group = quartile[~selected[quartile]]
            data["unselected_error_by_entropy_quartile"].append({
                "count": len(group), "errors": int((~found[group]).sum()),
            })
        summaries[name] = data
    summaries["random_expected"] = {
        key: (summaries["random"][key] + summaries["random_complement"][key]) / 2
        for key in ("accuracy", "error", "passes", "signed_deviation", "absolute_deviation",
                    "harmful_flip_rate", "helpful_flip_rate", "selected_rate")
    }
    return {"actual_cache_forwards": result.actual_cache_forwards, "policies": summaries}


def chunk_totals(result, label_ids, labels):
    labels = _aligned_labels(result, label_ids, labels)
    correct = (result.predictions == labels).reshape(len(POLICIES), -1, CHUNK_SIZE).sum(axis=2)
    cost = result.logical_passes.reshape(len(POLICIES), -1, CHUNK_SIZE).sum(axis=2)
    return correct, cost


def paired_analysis(correct, cost, *, draws=10000):
    """Inputs share shape (three seeds, eight conditions, eight policies, twenty chunks)."""
    correct, cost = np.asarray(correct), np.asarray(cost)
    if correct.shape != (3, 8, len(POLICIES), 20) or cost.shape != correct.shape or draws < 1:
        raise ValueError("Expected the locked three-seed, eight-condition paired chunk grid")

    def effects(counts, passes):
        h1 = (np.abs(passes[:, :, 3] - 3) - np.abs(passes[:, :, 4] - 3)).mean(axis=1)
        h2 = (counts[:, :, 5] - (counts[:, :, _RANDOM] + counts[:, :, _COMPLEMENT]) / 2).mean(axis=1)
        return np.stack((h1, h2 * 100), axis=1)

    observed = effects(correct.mean(axis=-1) / CHUNK_SIZE, cost.mean(axis=-1) / CHUNK_SIZE)
    rng = np.random.Generator(np.random.PCG64(20261204))
    samples = np.empty((draws, 2))
    for j in range(draws):
        ids = rng.integers(0, 20, 20)
        samples[j] = effects(correct[..., ids].mean(axis=-1) / CHUNK_SIZE,
                             cost[..., ids].mean(axis=-1) / CHUNK_SIZE).mean(axis=0)
    return {
        name: {
            "seed_effects": observed[:, i].tolist(),
            "mean": float(observed[:, i].mean()), "sample_sd": float(observed[:, i].std(ddof=1)),
            "ci95": np.quantile(samples[:, i], [0.025, 0.975]).tolist(),
            "ci97_5": np.quantile(samples[:, i], [0.0125, 0.9875]).tolist(),
        }
        for i, name in enumerate(("budget_drift_reduction", "accuracy_gain_pp"))
    }
