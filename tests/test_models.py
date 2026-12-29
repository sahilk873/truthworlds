import numpy as np
import pytest
import torch

from truthworlds.models import Edit, Read
from truthworlds.models.extract import Activations, extract
from truthworlds.worlds import DOMAINS, FORMS, build_block, sample_blocks
from truthworlds.worlds.design import SCENARIOS


def encode(encoder, examples):
    return encoder.encode([e.prompt for e in examples], [e.spans for e in examples])


def test_positions_point_at_the_right_tokens(encoder, tokenizer):
    blocks = sample_blocks(1, DOMAINS, SCENARIOS, FORMS)
    ex = [e for b in blocks for e in build_block(b, 1, 0)]
    batch = encode(encoder, ex)
    for i, e in enumerate(ex):
        token = {
            site: tokenizer.convert_ids_to_tokens(int(batch.ids[i, pos[i]]))
            for site, pos in batch.positions.items()
        }
        assert token["world_value"] == e.values[e.w]
        assert token["claim_value"].lower() == e.values[e.p]
        assert token["last"] == ":"


def test_padding_does_not_change_results(tl_backend, encoder, examples):
    short = min(examples, key=lambda e: len(e.prompt))
    long = build_block(sample_blocks(1, ["job"], ["alias"], ["embedded"])[0], 1, 0)[1]
    alone = tl_backend.run(encode(encoder, [short]))
    padded = tl_backend.run(encode(encoder, [short, long]))
    assert torch.allclose(alone.logits[0], padded.logits[0], atol=1e-5)


def test_backends_agree_on_reads_and_edits(tl_backend, nn_backend, encoder, examples):
    batch = encode(encoder, examples[:6])
    reads = [Read(i, batch.positions[s]) for i in (2, 0, 1) for s in ("last", "world_value")]
    edits = [Edit(1, batch.positions["world_value"], lambda h: -2 * h)]
    for kwargs in ({}, {"edits": edits}):
        a, b = tl_backend.run(batch, reads, **kwargs), nn_backend.run(batch, reads, **kwargs)
        assert torch.allclose(a.logits, b.logits, atol=1e-4)
        for x, y in zip(a.reads, b.reads, strict=True):
            assert torch.allclose(x, y, atol=1e-4)
    clean = tl_backend.run(batch).logits
    assert not torch.allclose(clean, tl_backend.run(batch, edits=edits).logits, atol=1e-2)


def test_edits_are_causal_and_local(tl_backend, encoder, examples):
    batch = encode(encoder, examples[:4])
    site = batch.positions["claim_value"]
    reads = [Read(2, batch.positions["world_value"]), Read(2, batch.positions["last"])]
    clean = tl_backend.run(batch, reads)
    edited = tl_backend.run(batch, reads, [Edit(0, site, lambda h: h + 1)])
    assert torch.allclose(clean.reads[0], edited.reads[0])  # earlier token untouched
    assert not torch.allclose(clean.reads[1], edited.reads[1])


def test_nnsight_rejects_components_it_cannot_reach(nn_backend, encoder, examples):
    batch = encode(encoder, examples[:1])
    with pytest.raises(NotImplementedError):
        nn_backend.run(batch, [Read(0, batch.positions["last"], "attn_out")])


def test_extract_builds_factorial_tensors(tl_backend, encoder, examples, tmp_path):
    acts = extract(tl_backend, encoder, examples, layers=(0, 2), batch_size=7)
    blocks = acts.blocks(2, "last")
    assert len(blocks) == 2
    assert all(b.shape == (2, 3, 3, 2, 32) for b in blocks.values())
    one = tl_backend.run(
        encode(encoder, [examples[5]]), [Read(2, encode(encoder, [examples[5]]).positions["last"])]
    )
    assert np.allclose(acts.states[5, 1, 2], one.reads[0][0], atol=1e-4)
    acts.save(tmp_path / "a.npz")
    loaded = Activations.load(tmp_path / "a.npz", examples)
    assert np.allclose(loaded.states, acts.states, atol=1e-2)
    huge = Activations(examples, acts.layers, acts.states * 1e6, acts.logit_diff, acts.answer_logits)
    huge.save(tmp_path / "b.npz")
    reloaded = Activations.load(tmp_path / "b.npz", examples).states
    assert np.allclose(reloaded / 1e6, acts.states, atol=1e-2)
    with pytest.raises(ValueError, match="canonical"):
        Activations(
            examples[1:], acts.layers, acts.states[1:], acts.logit_diff[1:], acts.answer_logits[1:]
        ).blocks(2, "last")


def test_world_token_cannot_see_the_claim(tl_backend, encoder, examples):
    """Why pipeline.POST_CLAIM leaves the world token out of the interaction analysis."""
    acts = extract(tl_backend, encoder, examples, (0, 1, 2), batch_size=8)
    for layer in acts.layers:
        for x in acts.blocks(layer, "world_value").values():
            assert np.allclose(x, x[:, :, :1, :1], atol=1e-3)
