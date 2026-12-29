import numpy as np
import pytest

from truthworlds.reliability.calibration import (
    brier,
    expected_calibration_error,
    fit_temperature,
    probability,
)
from truthworlds.reliability.hallucination import (
    commitment_rate,
    detector_auroc,
    output_scores,
    probe_scores,
)
from truthworlds.reliability.selective import (
    aurc,
    excess_aurc,
    risk_controlled_threshold,
    risk_coverage,
    selective_risk,
)


@pytest.fixture
def overconfident():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 20_000)
    y = rng.random(len(z)) < probability(z)
    return 3 * z, y  # logits inflated by exactly 3


def test_temperature_scaling_recovers_inflation(overconfident):
    z, y = overconfident
    t = fit_temperature(z, y)
    assert t == pytest.approx(3, rel=0.05)
    before, after = probability(z), probability(z, t)
    assert expected_calibration_error(after, y) < 0.02 < expected_calibration_error(before, y)
    assert brier(after, y) < brier(before, y)


def test_risk_coverage():
    hit = np.array([1, 1, 0, 1], bool)
    cov, risk = risk_coverage(np.array([4, 3, 1, 2]), hit)
    assert cov.tolist() == [0.25, 0.5, 0.75, 1]
    assert risk.tolist() == [0, 0, 0, 0.25]
    assert excess_aurc(np.array([4, 3, 1, 2]), hit) == 0
    assert aurc(np.array([1, 2, 4, 3]), hit) > aurc(np.array([4, 3, 1, 2]), hit)


def test_risk_control_holds_at_the_promised_rate():
    violations, used = 0, 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        conf = rng.uniform(0.5, 1, 4000)
        hit = rng.random(4000) < conf
        t = risk_controlled_threshold(conf[:2000], hit[:2000], target=0.15)
        if t is not None:
            used += 1
            violations += (1 - (1 + t) / 2) > 0.15  # exact risk above threshold t
    assert used > 150
    assert violations / used <= 0.05
    assert risk_controlled_threshold(np.ones(50), np.zeros(50, bool), 0.1) is None
    assert selective_risk(np.zeros(3), np.ones(3), 1.0)[0] == 0


def test_hallucination_detectors():
    rng = np.random.default_rng(0)
    supported = np.tile([True, False], 100)
    groups = np.repeat(["a", "b"], 100)
    logits = rng.normal(size=(200, 3))
    logits[~supported, 2] += 6
    scores = output_scores(logits)
    states = rng.normal(size=(200, 20))
    states[~supported, 0] += 5
    scores["probe"] = probe_scores(states, supported, groups)
    scores["noise"] = rng.normal(size=200)
    auc = detector_auroc(scores, supported, groups)
    assert auc["verbal_unknown"] > 0.95 and auc["probe"] > 0.95
    assert abs(auc["noise"] - 0.5) < 0.15
    rate = commitment_rate(logits, np.where(supported, "supported", "absent"))
    assert rate["absent"] < 0.1 < rate["supported"]
    with pytest.raises(ValueError, match="two domains"):
        probe_scores(states, supported, np.full(200, "a"))
