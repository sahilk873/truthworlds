import numpy as np

from truthworlds.hypotheses import onset
from truthworlds.stats import Estimate, benjamini_hochberg, cluster_bootstrap, sign_flip_test


def test_cluster_bootstrap_is_wider_than_naive_when_clusters_agree():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(10), 50)
    values = rng.standard_normal(10)[clusters] + 0.01 * rng.standard_normal(500)
    grouped = cluster_bootstrap(values, clusters)
    naive = cluster_bootstrap(values, np.arange(500))
    assert grouped.high - grouped.low > 3 * (naive.high - naive.low)


def test_sign_flip_test():
    assert sign_flip_test(np.full(12, 0.5)) < 0.01
    assert sign_flip_test(np.array([1.0, -1.0, 0.5, -0.5])) > 0.5


def test_benjamini_hochberg_matches_reference():
    got = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(got, [0.04, 0.16 / 3, 0.16 / 3, 0.5])


def test_onset_requires_persistence():
    on, off = Estimate(1, 0.5, 2), Estimate(0, -1, 1)
    assert onset([off, on, off, on, on]) == 3
    assert onset([on, off]) is None
