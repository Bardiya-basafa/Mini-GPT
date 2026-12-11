"""Generation: KV cache equivalence and sampling filters."""

from __future__ import annotations

import pytest
import torch

from model.generate import generate, sample_next_token


@pytest.mark.parametrize("pos", ["learned", "rope"])
@pytest.mark.parametrize("attn", ["manual", "sdpa"])
def test_kv_cache_logits_match_full_forward(make_model, pos, attn):
    """Prefill + one-token decode steps must reproduce the full forward pass's logits."""
    model = make_model(pos_encoding=pos, attn_impl=attn)
    idx = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        full, _ = model(idx)
        cache = model.new_kv_cache()
        pre, _ = model(idx[:, :8], kv_cache=cache)
        steps = [pre]
        for t in range(8, 20):
            out, _ = model(idx[:, t:t + 1], kv_cache=cache)
            steps.append(out)
        # A multi-token chunk on top of an existing cache (exercises the offset mask).
        cache2 = model.new_kv_cache()
        a, _ = model(idx[:, :5], kv_cache=cache2)
        b, _ = model(idx[:, 5:20], kv_cache=cache2)
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-5)
    assert torch.allclose(torch.cat([a, b], dim=1), full, atol=1e-5)


@pytest.mark.parametrize("pos", ["learned", "rope"])
def test_greedy_generation_identical_with_and_without_cache(make_model, pos):
    model = make_model(pos_encoding=pos)
    prompt = torch.randint(0, 64, (3, 4))
    n_new = model.config.block_size - 4  # fill the whole context
    a = generate(model, prompt, n_new, greedy=True, use_kv_cache=False)
    b = generate(model, prompt, n_new, greedy=True, use_kv_cache=True)
    assert a.shape == (3, 32)
    assert torch.equal(a, b)


def test_generation_beyond_block_size_runs(make_model):
    """Past block_size the cache is rebuilt; it must keep working (outputs may differ from no-cache)."""
    model = make_model()
    prompt = torch.randint(0, 64, (1, 4))
    out = generate(model, prompt, 80, temperature=1.0, top_k=10, use_kv_cache=True)
    assert out.shape == (1, 84)
    out = generate(model, prompt, 80, temperature=1.0, use_kv_cache=False)
    assert out.shape == (1, 84)


def test_eos_stops_generation(make_model):
    model = make_model()
    prompt = torch.randint(0, 64, (1, 3))
    first = generate(model, prompt, 1, greedy=True)[0, -1].item()
    out = generate(model, prompt, 20, greedy=True, eos_token_id=first)
    assert out.shape[1] == 4 and out[0, -1].item() == first


def test_top_k_restricts_support():
    logits = torch.tensor([[5.0, 4.0, 3.0, 0.0, -1.0]])
    g = torch.Generator().manual_seed(0)
    samples = {sample_next_token(logits, top_k=2, generator=g).item() for _ in range(300)}
    assert samples <= {0, 1} and len(samples) == 2


def test_top_p_restricts_support():
    # probs ~ [0.64, 0.24, 0.09, 0.03, ...]; top_p=0.8 keeps exactly the first two
    logits = torch.log(torch.tensor([[0.64, 0.24, 0.09, 0.03]]))
    g = torch.Generator().manual_seed(0)
    samples = {sample_next_token(logits, top_p=0.8, generator=g).item() for _ in range(300)}
    assert samples == {0, 1}
    # the most likely token is always kept, even with a tiny top_p
    assert {sample_next_token(logits, top_p=0.01, generator=g).item() for _ in range(50)} == {0}


def test_greedy_and_zero_temperature_are_argmax():
    logits = torch.randn(4, 50)
    assert torch.equal(sample_next_token(logits, greedy=True)[:, 0], logits.argmax(-1))
    assert torch.equal(sample_next_token(logits, temperature=0.0)[:, 0], logits.argmax(-1))
