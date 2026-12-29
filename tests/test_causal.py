import numpy as np
import pytest
import torch

from truthworlds.causal.interventions import (
    Effect,
    Intervener,
    recovered,
    sign_flip,
    world_pairs,
)
from truthworlds.causal.mediation import Mediator, mediate
from truthworlds.causal.sae import ablate_features, encode, profile_features


@pytest.fixture(scope="module")
def intervener(tl_backend, encoder):
    return Intervener(tl_backend, encoder, batch_size=5)


@pytest.fixture(scope="module")
def pairs(examples):
    return world_pairs(examples, n_per_kind=2)


def test_pairs_change_only_the_world(pairs):
    kinds = {p.kind for p in pairs}
    assert kinds == {"make", "break", "neutral"}
    for p in pairs:
        assert (p.base.p, p.base.r, p.base.negated) == (p.source.p, p.source.r, p.source.negated)
        assert p.base.w != p.source.w
        assert p.base.prompt.split("Claim:")[1] == p.source.prompt.split("Claim:")[1]


def test_patching_the_final_state_reproduces_the_source(intervener, pairs):
    effects = intervener.interchange(pairs, [2], "last", {2: {"all": np.eye(32)}})
    for e in effects:
        assert e.patched == pytest.approx(e.source, abs=1e-3)
    assert recovered(effects) == pytest.approx(1, abs=1e-3)


def test_empty_edit_does_nothing(intervener, pairs):
    zero = intervener.steer(pairs, 1, "last", {"zero": np.zeros(32)})
    assert all(abs(e.delta) < 1e-5 for e in zero)


def test_rank_one_interchange_is_weaker_than_full(intervener, pairs):
    q = np.linalg.qr(np.random.default_rng(0).standard_normal((32, 1)))[0].T
    effects = intervener.interchange(pairs, [1], "last", {1: {"line": q}})
    size = lambda n: np.mean([abs(e.delta) for e in effects if e.subspace == n])  # noqa: E731
    assert 0 < size("line") < size("full")


def test_ablating_everything_gives_a_constant(intervener, examples):
    out = intervener.ablate(examples[:8], 2, "last", {"all": np.eye(32)}, np.ones(32))
    assert np.ptp(out["all"]) < 1e-3 < np.ptp(out["clean"])


def _effect(kind, delta):
    return Effect("b", "d", False, kind, "steer", "x", "last", 0, 0.0, 0.0, delta)


def test_sign_flip_separates_relational_from_directional():
    relational = sign_flip([_effect("make", 2), _effect("break", -2), _effect("neutral", 0)])
    assert (relational.relational, relational.offset, relational.leakage) == (2, 0, 0)
    directional = sign_flip([_effect(k, 2) for k in ("make", "break", "neutral")])
    assert (directional.relational, directional.offset, directional.leakage) == (0, 2, 2)


def test_mediation_identities(intervener, pairs):
    final, early_world, attn, head = mediate(
        intervener,
        pairs,
        [
            Mediator(2, "last"),
            Mediator(0, "world_value"),
            Mediator(1, "last", "attn_out"),
            Mediator(1, "last", "z", head=0),
        ],
    )
    # the last residual state screens off everything upstream
    assert np.allclose(final.indirect, final.total, atol=1e-3)
    assert np.allclose(final.direct, 0, atol=1e-3)
    for m in (early_world, attn, head):
        assert np.allclose(m.total, m.indirect + m.direct + m.interaction)
        assert np.abs(m.indirect).max() > 1e-6
    with pytest.raises(ValueError, match="head"):
        Mediator(0, "last", "attn_out", head=1)


def test_all_heads_together_equal_the_attention_output(tl_backend, encoder, examples):
    from truthworlds.models import Edit, Read

    enc = lambda e: encoder.encode([e.prompt], [e.spans])  # noqa: E731
    a, b = enc(examples[0]), enc(examples[9])
    donors = tl_backend.run(
        b, [Read(1, b.positions["last"], "z"), Read(1, b.positions["last"], "attn_out")]
    ).reads
    by_head = tl_backend.run(a, edits=[Edit(1, a.positions["last"], lambda h: donors[0], "z")])
    whole = tl_backend.run(a, edits=[Edit(1, a.positions["last"], lambda h: donors[1], "attn_out")])
    assert torch.allclose(by_head.logits, whole.logits, atol=1e-4)


def test_feature_roles_are_recovered():
    rng = np.random.default_rng(0)
    k, r = 4, 4
    match = np.eye(k)
    y = np.stack([match, 1 - match], -1)
    x = rng.random((r, k, k, 2, 6)) * 0.05
    x[..., 0] += (np.arange(k) == 1)[None, :, None, None]  # world says value 1
    x[..., 1] += (np.arange(k) == 2)[None, None, :, None]  # claim says value 2
    x[..., 2] += y[None]
    x[..., 3] += match[None, :, :, None]
    x[:, 1, 1, :, 4] += 1  # fires only for one specific match
    prof = profile_features([x])
    for i, role in enumerate(("world", "claim", "truth", "match", "conjunction")):
        assert prof.top(role, 1)[0] == i
    controls = prof.matched_controls(np.array([2]))
    assert 2 not in controls and 3 not in controls


def test_sae_feature_ablation(intervener, examples):
    from sae_lens import StandardSAE, StandardSAEConfig

    torch.manual_seed(0)
    sae = StandardSAE(StandardSAEConfig(d_in=32, d_sae=64))
    with torch.no_grad():
        sae.W_enc.normal_()
        sae.W_dec.normal_()
    acts = encode(sae, np.random.default_rng(0).standard_normal((2, 3, 32)).astype(np.float32))
    assert acts.shape == (2, 3, 64)
    none = ablate_features(intervener, sae, examples[:4], 1, "last", np.array([], int))
    some = ablate_features(intervener, sae, examples[:4], 1, "last", np.arange(20))
    clean = intervener.ablate(examples[:4], 1, "last", {}, np.zeros(32))["clean"]
    assert np.allclose(none, clean, atol=1e-4)
    assert not np.allclose(some, clean, atol=1e-4)
