"""Shared fixtures: tiny models and a tiny on-disk dataset, so the suite runs on CPU in seconds."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from model.config import GPTConfig
from model.gpt import GPT


def tiny_config(**overrides) -> GPTConfig:
    base = dict(vocab_size=64, block_size=32, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    base.update(overrides)
    return GPTConfig(**base)


@pytest.fixture
def make_model():
    """Factory: make_model(pos_encoding="rope", ...) -> deterministic tiny GPT in eval mode."""

    def _make(seed: int = 0, **overrides) -> GPT:
        torch.manual_seed(seed)
        return GPT(tiny_config(**overrides)).eval()

    return _make


@pytest.fixture
def tiny_dataset(tmp_path):
    """Random uint16 train/val .bin files plus meta.json, in the layout data.prepare writes."""
    d = tmp_path / "data"
    d.mkdir()
    rng = np.random.default_rng(0)
    vocab = 64
    for split, n in (("train", 5000), ("val", 1000)):
        rng.integers(0, vocab, size=n, dtype=np.uint16).tofile(d / f"{split}.bin")
    meta = {"vocab_size": vocab, "eot_token_id": vocab - 1,
            "splits": {"train": {"n_tokens": 5000, "n_bytes": 15000, "n_docs": 50},
                       "val": {"n_tokens": 1000, "n_bytes": 3000, "n_docs": 10}}}
    (d / "meta.json").write_text(json.dumps(meta))
    return d
