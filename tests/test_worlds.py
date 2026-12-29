import itertools

import numpy as np
import pytest

from truthworlds.worlds import (
    DOMAINS,
    FORMS,
    Block,
    Proposition,
    Truth,
    World,
    balanced,
    build_block,
    evaluate,
    load,
    sample_blocks,
    save,
    unsupported,
)
from truthworlds.worlds.design import SCENARIOS

ALL = [b for b in sample_blocks(2, DOMAINS, SCENARIOS, FORMS, k=4)]


def test_symbolic_semantics():
    w = World("color", ("cup", "ball"), {"ball": "red"}, alias={"cup": "ball"})
    assert evaluate(w, Proposition("cup", "red")) is Truth.TRUE
    assert evaluate(w, Proposition("cup", "red", negated=True)) is Truth.FALSE
    assert evaluate(w, Proposition("cup", "blue", negated=True)) is Truth.TRUE
    assert evaluate(w, Proposition("lamp", "red")) is Truth.UNKNOWN
    with pytest.raises(ValueError, match="cycle"):
        World("color", (), {}, alias={"a": "b", "b": "a"}).value_of("a")


@pytest.mark.parametrize("block", ALL, ids=lambda b: b.id)
def test_block_is_a_valid_factorial(block):
    k = len(block.values)
    ex = build_block(block, replicates=2, seed=0)
    assert [(e.r, e.w, e.p, e.negated) for e in ex] == list(
        itertools.product(range(2), range(k), range(k), (False, True))
    )
    for e in ex:
        assert e.truth == ((e.w == e.p) != e.negated)
        # the recorded spans really are the values they claim to be
        s, t = e.spans["world_value"]
        assert e.prompt[s:t] == e.values[e.w]
        s, t = e.spans["claim_value"]
        assert e.prompt[s:t].lower() == e.values[e.p]
        # no value is identifiable by mere absence from the context
        facts = e.prompt.split("\nClaim:")[0]
        assert all(v in facts for v in e.values)
        assert "{" not in e.prompt


def test_truth_is_orthogonal_to_main_effects():
    ex = build_block(ALL[0], replicates=1, seed=0)
    y = np.array([e.truth for e in ex], float).reshape(4, 4, 2)
    match = (y[..., 0] - y[..., 1]) / 2
    assert np.allclose(match.mean(0), match.mean())
    assert np.allclose(match.mean(1), match.mean())
    assert np.allclose(y.mean(-1), 0.5)


def test_statement_order_is_fixed_within_replicate():
    block = Block("color", "static", "base", "cup", ("red", "blue", "green", "black"))
    ex = build_block(block, replicates=1, seed=1)
    positions = {
        e.prompt.split("Claim:")[0]
        .split(". ")
        .index(next(s for s in e.prompt.split("Claim:")[0].split(". ") if "cup" in s))
        for e in ex
    }
    assert len(positions) == 1


def test_generation_is_deterministic_and_seed_sensitive():
    assert build_block(ALL[0], 2, 0) == build_block(ALL[0], 2, 0)
    assert build_block(ALL[0], 2, 0) != build_block(ALL[0], 2, 1)


def test_heldout_split_is_disjoint():
    a = sample_blocks(4, ["color"], split="train")
    b = sample_blocks(4, ["color"], split="heldout")
    assert not {x.entity for x in a} & {x.entity for x in b}
    assert not {v for x in a for v in x.values} & {v for x in b for v in x.values}


def test_balanced_removes_the_polarity_heuristic():
    ex = balanced([e for b in ALL for e in build_block(b, 1, 0)])
    for negated in (False, True):
        labels = [e.truth for e in ex if e.negated is negated]
        assert np.mean(labels) == 0.5
    updated = [e for e in ex if e.scenario == "updated" and not e.match]
    assert all(e.stale_lure for e in updated if e.domain != "canonical")


def test_canonical_blocks_contain_the_prior():
    for b in ALL:
        if b.domain == "canonical":
            assert DOMAINS["canonical"].priors[b.entity] in b.values


def test_unsupported_triplets_leave_no_surface_cue():
    source = [e for b in ALL if b.scenario == "static" for e in balanced(build_block(b, 2, 0))]
    ex = unsupported(source)
    assert {e.label for e in ex} == {"True", "False", "Unknown"}
    for triplet in zip(ex[::3], ex[1::3], ex[2::3], strict=True):
        facts = [e.prompt.split("\nClaim:")[0] for e in triplet]
        assert len(set(facts)) == 1
        assert len({(e.p, e.negated, e.form) for e in triplet}) == 1
        supported, mentioned, absent = triplet
        assert supported.label != "Unknown"
        assert mentioned.label == absent.label == "Unknown"
        assert supported.entity in facts[0] and mentioned.entity in facts[0]
        assert absent.entity not in facts[0].replace(".", "").split()
    # answerable items are balanced between true and false, not all matches
    assert np.mean([e.truth for e in ex if e.tags["support"] == "supported"]) == 0.5


def test_roundtrip(tmp_path):
    ex = build_block(ALL[0], 1, 0)
    save(ex, tmp_path / "x.jsonl")
    assert load(tmp_path / "x.jsonl") == ex
