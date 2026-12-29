import numpy as np
import pytest

from truthworlds.geometry.decompose import (
    COMPONENTS,
    PARITIES,
    ProfileEstimator,
    block_energies,
    dimensions,
    project_cells,
    projectors,
    trivial_direction,
)
from truthworlds.geometry.probes import (
    AdditiveProbe,
    BilinearProbe,
    direction_auroc,
    transfer_matrix,
    truth_direction,
)
from truthworlds.geometry.simulate import plant
from truthworlds.geometry.subspace import (
    ablate,
    fit_subspaces,
    interchange,
    orthonormal,
    principal_angles,
    random_subspace,
    world_shift,
)
from truthworlds.hypotheses import judge


@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_projectors_are_a_complete_orthogonal_decomposition(k):
    ps = projectors(k)
    assert np.allclose(sum(ps.values()), np.eye(k * k))
    for a, pa in ps.items():
        assert np.allclose(pa, pa.T)
        for b, pb in ps.items():
            assert np.allclose(pa @ pb, pa if a == b else 0)
    assert dimensions(k) == {
        "mean": 1,
        "world": k - 1,
        "claim": k - 1,
        "trivial": 1,
        "standard": k - 1,
        "sym_rest": k * (k - 3) // 2,
        "alt": (k - 1) * (k - 2) // 2,
    }


def test_projectors_commute_with_relabelling():
    k = 5
    perm = np.random.default_rng(0).permutation(k)
    g = np.kron(np.eye(k)[perm], np.eye(k)[perm])
    for p in projectors(k).values():
        assert np.allclose(g @ p, p @ g)
    # and the trivial piece is exactly what relabelling leaves alone
    x = np.random.default_rng(1).standard_normal((k, k, 3))
    t = project_cells(x, "trivial")
    assert np.allclose(t[perm][:, perm], t)


def test_energy_is_conserved():
    x = np.random.default_rng(0).standard_normal((3, 4, 4, 2, 7))
    e = block_energies(x, cross_validate=False)
    assert set(e) == {(q, c) for q in PARITIES for c in COMPONENTS}
    assert np.isclose(sum(e.values()), (x**2).sum() / 3 / 16 / 2)


def test_cross_validated_energy_is_unbiased_under_noise():
    rng = np.random.default_rng(0)
    draws = [block_energies(rng.standard_normal((3, 4, 4, 2, 20))) for _ in range(300)]
    for key in draws[0]:
        v = np.array([d[key] for d in draws])
        assert abs(v.mean()) < 4 * v.std() / np.sqrt(len(v))
    naive = block_energies(rng.standard_normal((3, 4, 4, 2, 20)), cross_validate=False)
    assert naive["odd", "alt"] > 0.5  # what the correction removes


def test_trivial_direction_recovers_contrast_despite_main_effects():
    rng = np.random.default_rng(0)
    k, d = 4, 16
    t, match = rng.standard_normal((2, d))
    y = np.eye(k)[:, :, None] * np.array([1.0, -1.0])
    x = (
        rng.standard_normal((k, 1, 1, d)) * 5
        + rng.standard_normal((1, k, 1, d)) * 5
        + rng.standard_normal((1, 1, 2, d)) * 5
        + y[..., None] * t
        + np.eye(k)[:, :, None, None] * match
    )
    assert np.allclose(trivial_direction(x, "odd"), t)
    assert np.allclose(trivial_direction(x, "even"), match)


@pytest.mark.parametrize(
    ("hypothesis", "verdict"),
    [
        ("shortcut", "not detected"),
        ("universal", "universal direction"),
        ("match_only", "polarity-blind comparator"),
        ("local", "context-bound direction"),
        ("relational", "content-specific relation"),
        ("two_stage", "mixed"),
    ],
)
def test_planted_geometry_is_identified(hypothesis, verdict):
    planted = plant(hypothesis, seed=3)
    assert judge(ProfileEstimator.fit(planted.blocks, planted.groups), 200).verdict == verdict


def test_transfer_separates_universal_from_local():
    def off_diagonal(name):
        p = plant(name, seed=1)
        ctx = {g: [b for b, h in zip(p.blocks, p.groups, strict=True) if h == g] for g in set(p.groups)}
        _, m = transfer_matrix(ctx)
        return m[~np.eye(len(m), dtype=bool)].mean()

    assert off_diagonal("universal") > 0.95
    assert abs(off_diagonal("local") - 0.5) < 0.12


def test_match_direction_does_not_pass_for_truth():
    p = plant("match_only", seed=0)
    assert abs(direction_auroc(p.blocks, truth_direction(p.blocks)) - 0.5) < 0.15


def _pairs(codes_w, codes_c, values, n, rng, noise=0.1):
    w, c = rng.choice(values, n), rng.choice(values, n)
    c = np.where(rng.random(n) < 0.5, w, c)
    d = codes_w.shape[1]
    return (
        codes_w[w] + noise * rng.standard_normal((n, d)),
        codes_c[c] + noise * rng.standard_normal((n, d)),
        w == c,
    )


def test_bilinear_probe_generalises_to_unseen_values_and_additive_cannot():
    rng = np.random.default_rng(0)
    codes = rng.standard_normal((60, 16))
    rotation = np.linalg.qr(rng.standard_normal((16, 16)))[0]
    train = _pairs(codes, codes @ rotation, np.arange(40), 3000, rng)
    test = _pairs(codes, codes @ rotation, np.arange(40, 60), 1000, rng)
    from sklearn.metrics import roc_auc_score

    bilinear = BilinearProbe(rank=16, dim=16).fit(*train)
    additive = AdditiveProbe(dim=16).fit(*train)
    assert roc_auc_score(test[2], bilinear.score(*test[:2])) > 0.9
    assert abs(roc_auc_score(test[2], additive.score(*test[:2])) - 0.5) < 0.1


def test_subspace_operations():
    rng = np.random.default_rng(0)
    q = random_subspace(10, 3, rng)
    a, b = rng.standard_normal((2, 5, 10))
    out = interchange(a, b, q)
    assert np.allclose(out @ q.T, b @ q.T)
    rest = np.eye(10) - q.T @ q
    assert np.allclose(out @ rest, a @ rest)
    assert np.allclose(interchange(a, b, np.eye(10)), b)
    assert np.allclose(ablate(a, q, b.mean(0)) @ q.T, b.mean(0) @ q.T)
    assert np.allclose(principal_angles(q, q), 0, atol=1e-6)


def test_fitted_subspaces_are_orthonormal_and_content_excludes_universal():
    p = plant("two_stage", seed=0)
    s = fit_subspaces(p.blocks[0], p.blocks[6:], rank=6)
    for q in s.values():
        assert np.allclose(q @ q.T, np.eye(len(q)), atol=1e-8)
    for name in ("universal", "local"):
        assert np.allclose(s["content"] @ s[name].T, 0, atol=1e-8)
    assert len(s["random"]) == len(s["content"]) == 6
    assert set(fit_subspaces(p.blocks[0], [], 6, sees_claim=False)) == {"world", "random"}
    planted = orthonormal(truth_direction(p.blocks[:6]))
    assert abs(planted @ s["truth"].T) > 0.9


def test_world_shift_is_blind_to_the_claim():
    x = np.zeros((2, 4, 4, 2, 3))
    x[:, 2, ..., 0] = 1  # world effect
    x[:, :, 1, :, 1] = 7  # claim effect
    assert np.allclose(world_shift(x, 0, 2), [1, 0, 0])
