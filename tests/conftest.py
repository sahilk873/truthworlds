"""A tiny randomly initialised Qwen2 and a word-level tokenizer: no downloads, runs in CI."""

import copy

import pytest
import torch
from tokenizers import Tokenizer, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from truthworlds.models import NNsightBackend, PromptEncoder, TransformerLensBackend
from truthworlds.worlds import DOMAINS, FORMS, build_block, sample_blocks
from truthworlds.worlds.design import SCENARIOS


@pytest.fixture(scope="session")
def tokenizer():
    split = pre_tokenizers.Whitespace()
    vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2}
    texts = ["Answer: True False Unknown x"]
    for block in sample_blocks(3, DOMAINS, SCENARIOS, FORMS):
        texts += [e.prompt for e in build_block(block, 2, 0)]
    for text in texts:
        for word, _ in split.pre_tokenize_str(text):
            vocab.setdefault(word, len(vocab))
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = split
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>"
    )


@pytest.fixture(scope="session")
def hf_model(tokenizer):
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        initializer_range=0.2,  # large enough that context measurably moves the logits
        tie_word_embeddings=False,
        pad_token_id=1,
        eos_token_id=2,
    )
    model = Qwen2ForCausalLM(config).eval()
    model.set_attn_implementation("eager")
    return model


@pytest.fixture(scope="session")
def tl_backend(hf_model, tokenizer):
    from transformer_lens import TransformerBridge

    bridge = TransformerBridge.boot_transformers(
        "Qwen/Qwen2.5-0.5B-Instruct", hf_model=copy.deepcopy(hf_model), tokenizer=tokenizer
    )
    return TransformerLensBackend(bridge)


@pytest.fixture(scope="session")
def nn_backend(hf_model, tokenizer):
    return NNsightBackend.wrap(copy.deepcopy(hf_model), tokenizer)


@pytest.fixture(scope="session")
def encoder(tokenizer):
    return PromptEncoder(tokenizer, chat=False)


@pytest.fixture(scope="session")
def examples():
    blocks = sample_blocks(1, ["color", "job"], k=3)
    return [e for b in blocks for e in build_block(b, replicates=2, seed=0)]
