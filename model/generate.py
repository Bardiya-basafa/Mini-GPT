"""Autoregressive text generation: greedy, temperature, top-k and top-p sampling.

Everything here works on token ids; ``sample.py`` and ``evaluate.py`` handle
the tokenizer and the CLI.
"""

from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn.functional as F

from model.gpt import GPT


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    greedy: bool = False,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Choose the next token from logits of shape (B, V). Returns (B, 1).

    * **greedy** (or temperature 0): argmax. Deterministic, but small models
      tend to fall into repetitive loops.
    * **temperature**: divide logits by T before the softmax. T < 1 sharpens
      the distribution (safer, blander), T > 1 flattens it (more diverse,
      more errors).
    * **top-k**: sample only from the k most likely tokens.
    * **top-p / nucleus** (Holtzman et al., 2020): sample from the smallest
      set of tokens whose total probability is >= p. It adapts to the
      model's confidence: few candidates when it's sure, many when it isn't.
    """
    if greedy or temperature == 0.0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits.float() / temperature

    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth_value, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = probs.cumsum(dim=-1)
        # Drop a token if the tokens *before* it already reach top_p. Using
        # (cumulative - probs) always keeps the single most likely token.
        remove_sorted = (cumulative - probs) >= top_p
        sorted_logits = sorted_logits.masked_fill(remove_sorted, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    greedy: bool = False,
    use_kv_cache: bool = True,
    eos_token_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Extend ``idx`` (B, T) by up to ``max_new_tokens`` tokens.

    Args:
        model: The language model (switched to eval mode while generating).
        idx: Prompt token ids, shape (B, T).
        max_new_tokens: Maximum number of tokens to append.
        temperature, top_k, top_p, greedy: Decoding settings (see
            :func:`sample_next_token`).
        use_kv_cache: Reuse past keys/values instead of re-running the full
            context each step.
        eos_token_id: If given, a sequence that emits this token is finished
            (it is padded with EOS afterwards); generation stops early once
            every sequence in the batch is finished.
        generator: Optional ``torch.Generator`` for reproducible sampling.

    Returns:
        Tensor of shape (B, T + n_generated).

    About context length: without a cache, each step feeds the last
    ``block_size`` tokens (a sliding window). With learned absolute position
    embeddings the cache can't slide (every cached key was computed at a
    fixed position), so when it fills up we rebuild it from the most recent
    ``block_size // 2`` tokens. The two modes give identical outputs as long
    as prompt + generation fits in ``block_size``, which ``tests/`` checks.
    """
    was_training = model.training
    model.eval()
    block_size = model.config.block_size
    B = idx.size(0)
    finished = torch.zeros(B, dtype=torch.bool, device=idx.device)

    cache = None
    logits = None
    if use_kv_cache:
        cache = model.new_kv_cache()
        # Prefill: run the whole prompt once to fill the cache.
        logits, _ = model(idx[:, -block_size:], kv_cache=cache, last_only=True)
        logits = logits[:, -1, :]

    for step in range(max_new_tokens):
        if not use_kv_cache:
            logits, _ = model(idx[:, -block_size:], last_only=True)
            logits = logits[:, -1, :]

        next_token = sample_next_token(logits, temperature, top_k, top_p, greedy, generator)
        if eos_token_id is not None:
            next_token = torch.where(finished[:, None], torch.full_like(next_token, eos_token_id), next_token)
            finished |= next_token[:, 0] == eos_token_id
        idx = torch.cat([idx, next_token], dim=1)

        if eos_token_id is not None and bool(finished.all()):
            break
        if use_kv_cache and step < max_new_tokens - 1:
            if cache.pos >= block_size:
                # Cache full: rebuild it from a shorter window (see docstring).
                cache.reset()
                logits, _ = model(idx[:, -(block_size // 2):], kv_cache=cache, last_only=True)
            else:
                # Decode step: only the new token goes through the network.
                logits, _ = model(next_token, kv_cache=cache, last_only=True)
            logits = logits[:, -1, :]

    model.train(was_training)
    return idx


def benchmark_kv_cache(
    model: GPT,
    prompt: torch.Tensor,
    n_tokens: int,
    n_repeats: int = 3,
) -> dict:
    """Time greedy generation with and without the KV cache.

    Generates exactly ``n_tokens`` tokens (no EOS stopping) so both modes do
    the same amount of work, checks that the outputs are identical, and
    returns the timing (best of ``n_repeats``) and speedup.
    """
    device = prompt.device

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    results = {}
    outputs = {}
    for use_cache in (False, True):
        # Warm-up run (CUDA kernel selection, allocator) before timing.
        generate(model, prompt, min(8, n_tokens), greedy=True, use_kv_cache=use_cache)
        best = float("inf")
        for _ in range(n_repeats):
            _sync()
            t0 = time.perf_counter()
            out = generate(model, prompt, n_tokens, greedy=True, use_kv_cache=use_cache)
            _sync()
            best = min(best, time.perf_counter() - t0)
        key = "with_cache" if use_cache else "without_cache"
        results[key] = {"seconds": best, "tokens_per_sec": n_tokens * prompt.size(0) / best}
        outputs[key] = out

    a, b = outputs["without_cache"], outputs["with_cache"]
    identical = torch.equal(a, b)
    first_diff = None
    if not identical:
        diff = (a != b).any(dim=0).nonzero()
        first_diff = int(diff[0]) if len(diff) else None
    results.update(
        {
            "n_new_tokens": n_tokens,
            "prompt_len": prompt.size(1),
            "batch_size": prompt.size(0),
            "speedup": results["without_cache"]["seconds"] / results["with_cache"]["seconds"],
            "identical_outputs": identical,
            "first_divergence_index": first_diff,
        }
    )
    return results
