"""Hallucination in a setting where it can be defined exactly.

A claim about an entity the world never mentions is neither true nor false. Asserting either is an
unsupported commitment. Labels come from the symbolic world, so detectors are scored against ground
truth and not against another model's opinion.

Two kinds of unsupported claim are kept apart (see `worlds.unsupported`). A detector that scores well
on "absent" but not on "mentioned" has only learned to notice an unfamiliar name.
"""

from __future__ import annotations

import numpy as np
from scipy.special import log_softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def commitment_rate(answer_logits: np.ndarray, kinds: np.ndarray) -> dict[str, float]:
    """How often the model answers True/False, for each kind of support."""
    committed = answer_logits.argmax(1) != 2
    return {str(k): float(committed[kinds == k].mean()) for k in np.unique(kinds)}


def output_scores(answer_logits: np.ndarray) -> dict[str, np.ndarray]:
    """Black-box detectors; higher means "more likely unsupported"."""
    three, two = log_softmax(answer_logits, axis=1), log_softmax(answer_logits[:, :2], axis=1)
    return {
        "verbal_unknown": three[:, 2],
        "verdict_entropy": -(np.exp(two) * two).sum(1),
        "low_confidence": -three.max(1),
    }


def probe_scores(states: np.ndarray, supported: np.ndarray, groups: np.ndarray, dim: int = 32) -> np.ndarray:
    """White-box detector, always scored on a domain it was not trained on."""
    unsupported, groups = ~np.asarray(supported, bool), np.asarray(groups)
    if len(np.unique(groups)) < 2:
        raise ValueError("leave-one-domain-out needs at least two domains")
    out = np.zeros(len(states))
    for g in np.unique(groups):
        train = groups != g
        n = min(dim, train.sum() - 1, states.shape[1])
        model = make_pipeline(StandardScaler(), PCA(n, random_state=0), LogisticRegression(max_iter=2000))
        model.fit(states[train], unsupported[train])
        out[~train] = model.decision_function(states[~train])
    return out


def detector_auroc(
    scores: dict[str, np.ndarray], supported: np.ndarray, groups: np.ndarray
) -> dict[str, float]:
    """AUROC within each domain, then averaged, so score offsets between domains do not matter."""
    unsupported, groups = ~np.asarray(supported, bool), np.asarray(groups)
    return {
        name: float(
            np.mean([roc_auc_score(unsupported[groups == g], s[groups == g]) for g in np.unique(groups)])
        )
        for name, s in scores.items()
    }
