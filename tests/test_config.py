"""Config loading: inheritance, overrides, validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from utils.config import load_config

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def test_main_config_loads():
    cfg = load_config(CONFIGS / "main.yaml")
    assert cfg.model.n_layer == 6 and cfg.model.vocab_size == cfg.data.vocab_size == 4096
    assert cfg.tokens_per_step == 64 * 2 * 256


@pytest.mark.parametrize("path", sorted((CONFIGS / "ablations").glob("*.yaml")))
def test_all_ablation_configs_load(path):
    if path.name == "groups.yaml":
        return
    cfg = load_config(path)
    assert cfg.run_name.startswith("abl_")
    assert cfg.train.max_steps == 2000  # equal token budget for every ablation


def test_inherit_and_overrides():
    cfg = load_config(CONFIGS / "ablations" / "pos_rope.yaml", ["train.max_steps=7", "model.dropout=0.2"])
    assert cfg.model.pos_encoding == "rope" and cfg.train.max_steps == 7 and cfg.model.dropout == 0.2
    assert cfg.train.lr == 1e-3  # from main.yaml, two levels up


def test_unknown_key_is_rejected():
    with pytest.raises(KeyError):
        load_config(CONFIGS / "main.yaml", ["model.n_layers=3"])
