"""Model: shapes, causality, initial loss, overfitting, attention equivalence, parameter counts."""

from __future__ import annotations

import math

import pytest
import torch

from model.gpt import GPT
from tests.conftest import tiny_config

VARIANTS = [
    dict(pos_encoding="learned", attn_impl="manual"),
    dict(pos_encoding="learned", attn_impl="sdpa"),
    dict(pos_encoding="rope", attn_impl="manual"),
    dict(pos_encoding="rope", attn_impl="sdpa"),
]


@pytest.mark.parametrize("variant", VARIANTS)
def test_output_shapes(make_model, variant):
    model = make_model(**variant)
    idx = torch.randint(0, 64, (3, 17))
    logits, loss = model(idx)
    assert logits.shape == (3, 17, 64) and loss is None
    logits, loss = model(idx, targets=idx)
    assert logits.shape == (3, 17, 64) and loss.ndim == 0
    logits, _ = model(idx, last_only=True)
    assert logits.shape == (3, 1, 64)


@pytest.mark.parametrize("variant", VARIANTS)
def test_causality(make_model, variant):
    """Changing tokens after position t must not change the outputs at positions <= t."""
    model = make_model(**variant)
    torch.manual_seed(1)
    idx = torch.randint(0, 64, (2, 32))
    t = 12
    idx2 = idx.clone()
    idx2[:, t + 1:] = torch.randint(0, 64, (2, 32 - t - 1))
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(idx2)
    assert torch.allclose(a[:, : t + 1], b[:, : t + 1], atol=1e-6)
    assert not torch.allclose(a[:, t + 1:], b[:, t + 1:])  # and the future part *does* change


@pytest.mark.parametrize("vocab_size", [64, 512, 4096])
def test_initial_loss_is_log_vocab(make_model, vocab_size):
    """At init, predictions should be ~uniform, so loss ~ ln(V); a big gap means bad init."""
    model = make_model(vocab_size=vocab_size)
    idx = torch.randint(0, vocab_size, (8, 32))
    with torch.no_grad():
        _, loss = model(idx, targets=torch.randint(0, vocab_size, (8, 32)))
    assert abs(loss.item() - math.log(vocab_size)) < 0.1


@pytest.mark.parametrize("variant", [VARIANTS[0], VARIANTS[3]])
def test_overfits_single_batch(make_model, variant):
    """A working model + optimizer must be able to memorise one small batch."""
    model = make_model(n_embd=64, **variant).train()
    torch.manual_seed(0)
    x = torch.randint(0, 64, (4, 32))
    y = torch.randint(0, 64, (4, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, f"failed to overfit: loss={loss.item():.3f}"


@pytest.mark.parametrize("pos", ["learned", "rope"])
def test_manual_attention_matches_sdpa(make_model, pos):
    manual = make_model(seed=3, pos_encoding=pos, attn_impl="manual")
    sdpa = make_model(seed=3, pos_encoding=pos, attn_impl="sdpa")
    sdpa.load_state_dict(manual.state_dict())
    idx = torch.randint(0, 64, (2, 32))
    with torch.no_grad():
        a, _ = manual(idx)
        b, _ = sdpa(idx)
    assert torch.allclose(a, b, atol=1e-5)


def expected_params(V, T, L, d, tied=True, learned=True):
    """Closed-form count: per block 12d^2 + 13d (with biases), + embeddings + final LN."""
    n = L * (12 * d * d + 13 * d) + V * d + 2 * d
    n += T * d if learned else 0
    n += 0 if tied else V * d
    return n


@pytest.mark.parametrize("tied,pos", [(True, "learned"), (False, "learned"), (True, "rope")])
def test_param_count_formula(tied, pos):
    cfg = tiny_config(tie_weights=tied, pos_encoding=pos)
    model = GPT(cfg)
    exp = expected_params(cfg.vocab_size, cfg.block_size, cfg.n_layer, cfg.n_embd, tied, pos == "learned")
    assert model.num_params()["total"] == exp


def test_main_config_param_count():
    """The default (main) architecture is ~12.3M parameters."""
    from model.config import GPTConfig

    assert GPT(GPTConfig()).num_params()["total"] == expected_params(4096, 256, 6, 384) == 12_318_720


def test_weight_tying_shares_storage():
    tied = GPT(tiny_config(tie_weights=True))
    untied = GPT(tiny_config(tie_weights=False))
    assert tied.lm_head.weight.data_ptr() == tied.wte.weight.data_ptr()
    assert untied.lm_head.weight.data_ptr() != untied.wte.weight.data_ptr()


def test_optimizer_groups_decay_only_matrices():
    model = GPT(tiny_config())
    opt = model.configure_optimizer(0.1, 1e-3, (0.9, 0.95), 1e-8, "cpu")
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and all(p.dim() >= 2 for p in decay["params"])
    assert no_decay["weight_decay"] == 0.0 and all(p.dim() < 2 for p in no_decay["params"])
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n_opt == model.num_params()["total"]
