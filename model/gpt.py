"""A GPT-style decoder-only Transformer, written from scratch.

Architecture (Vaswani et al., 2017, with the GPT-2 changes from Radford et al., 2019):

    tokens -> token embedding (+ learned position embedding, unless RoPE)
           -> N x [ x + Attn(LN(x)) ; x + MLP(LN(x)) ]   (pre-LayerNorm blocks)
           -> final LayerNorm -> LM head (optionally tied to the embedding)

Pre-LN (LayerNorm *before* each sub-layer, as in GPT-2) leaves the residual
stream as a clean identity path from input to output. That keeps gradients
well-behaved and makes training stable without the careful warmup post-LN
needs.

Module names (``c_attn``, ``c_proj``, ``c_fc``, ``wte``, ``wpe``) follow
GPT-2 / nanoGPT so they're easy to compare against those codebases.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import GPTConfig


# ---------------------------------------------------------------------- #
# KV cache
# ---------------------------------------------------------------------- #
class KVCache:
    """Keys and values of past positions, for fast autoregressive decoding.

    Without a cache, producing token t+1 re-runs the whole model on all t
    previous tokens, so each step costs O(t) and the whole generation
    O(T^2). The keys/values of past positions never change (causal
    attention: a position only sees its past), so we store them and only
    run the newest token through the network at each step.

    Buffers are preallocated to ``max_len`` (the model's block size), so
    each step writes in place instead of concatenating tensors.
    """

    def __init__(self, n_layer: int, max_len: int):
        self.n_layer = n_layer
        self.max_len = max_len
        self.k: list[Optional[torch.Tensor]] = [None] * n_layer
        self.v: list[Optional[torch.Tensor]] = [None] * n_layer
        self.pos = 0  # number of positions already stored

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new keys/values (B, H, T, hd) for ``layer`` and return all stored so far."""
        B, H, T, hd = k.shape
        if self.k[layer] is None:
            # Allocate lazily so the cache matches the dtype/device produced
            # under autocast (fp16 on GPU) without the caller passing them in.
            self.k[layer] = torch.zeros(B, H, self.max_len, hd, dtype=k.dtype, device=k.device)
            self.v[layer] = torch.zeros(B, H, self.max_len, hd, dtype=v.dtype, device=v.device)
        start, end = self.pos, self.pos + T
        if end > self.max_len:
            raise RuntimeError(f"KV cache overflow: {end} > {self.max_len}")
        self.k[layer][:, :, start:end] = k
        self.v[layer][:, :, start:end] = v
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]

    def advance(self, n: int) -> None:
        """Called by the model after all layers have stored ``n`` new positions."""
        self.pos += n

    def reset(self) -> None:
        self.pos = 0


# ---------------------------------------------------------------------- #
# Rotary position embeddings (Su et al., 2021)
# ---------------------------------------------------------------------- #
def build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables of shape (seq_len, head_dim // 2).

    Feature pair i is rotated by angle ``pos * base^(-2i/head_dim)``. Low i
    rotates quickly (fine-grained position), high i slowly (coarse position),
    much like the sinusoidal encoding of the original Transformer.
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # (seq_len, head_dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate query/key vectors ``x`` (B, H, T, hd) by their position.

    The dot product of two rotated vectors depends only on the *difference*
    of their positions, so attention scores become a function of relative
    position. Learned absolute embeddings can't give you that.

    Uses the "rotate-half" layout (GPT-NeoX / LLaMA): feature i is paired
    with feature i + hd/2, which avoids strided indexing.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    # Cast to the activation dtype; under fp16 autocast, mixing an fp32 table
    # into the product would silently upcast q/k and break SDPA's dtype check.
    cos = cos.to(x.dtype)[None, None]
    sin = sin.to(x.dtype)[None, None]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# ---------------------------------------------------------------------- #
# Transformer components
# ---------------------------------------------------------------------- #
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Two interchangeable implementations:

    * ``manual``: the textbook formula ``softmax(QK^T / sqrt(d) + mask) V``,
      materialising the full (T x T) attention matrix. Easy to read and to
      inspect.
    * ``sdpa``: ``F.scaled_dot_product_attention``, which dispatches to fused
      kernels (memory-efficient / Flash attention). Same math, but faster
      and without storing the T x T matrix. A test checks that both give
      the same output.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.attn_impl = cfg.attn_impl
        self.dropout = cfg.dropout
        # One matmul produces Q, K and V for all heads at once.
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.RESIDUAL_PROJ = True  # marks it for scaled init (see GPT._init_weights)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # Lower-triangular mask: query i may attend to keys 0..i. Not
        # persistent: it's derived from block_size and needn't be in
        # checkpoints.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, hd): heads become a batch dimension.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        past = 0
        if kv_cache is not None:
            past = kv_cache.pos
            k, v = kv_cache.update(layer_idx, k, v)
        S = k.size(2)  # number of keys = past + T

        # The T new queries sit at absolute positions past..past+T-1 and may
        # see keys 0..(their position). That is rows past:past+T, columns
        # 0:S of the causal mask.
        mask = self.causal_mask[past : past + T, :S]
        dropout_p = self.dropout if self.training else 0.0

        if self.attn_impl == "sdpa":
            if T == 1:
                # One new query attends to every cached key: no mask needed.
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
            elif past == 0:
                # Plain causal attention: is_causal lets PyTorch use the fastest kernels.
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
            else:
                # Chunked prefill on top of a cache: is_causal would align the
                # mask top-left (wrong here), so pass the offset mask explicitly.
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)
        else:
            # Scaling by 1/sqrt(hd) keeps the logits' variance ~1 regardless of
            # head size, so softmax doesn't saturate at initialisation.
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # (B, H, T, S)
            att = att.masked_fill(~mask, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, H, T, hd)

        # Concatenate heads back: (B, H, T, hd) -> (B, T, C).
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear (4x expansion)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.n_embd
        self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        # GPT-2 uses the tanh approximation of GELU; we follow it.
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.c_proj.RESIDUAL_PROJ = True
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """A pre-LayerNorm Transformer block: ``x += attn(ln1(x)); x += mlp(ln2(x))``."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x, rope=None, kv_cache=None, layer_idx=0):
        x = x + self.attn(self.ln_1(x), rope=rope, kv_cache=kv_cache, layer_idx=layer_idx)
        x = x + self.mlp(self.ln_2(x))
        return x


# ---------------------------------------------------------------------- #
# The full model
# ---------------------------------------------------------------------- #
class GPT(nn.Module):
    """Decoder-only Transformer language model."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.config = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # With RoPE, position enters through the rotation of q/k inside
        # attention, so there's no additive position embedding.
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos_encoding == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            # Weight tying (Press & Wolf, 2017): the output projection reuses
            # the input embedding matrix. Tokens with similar meaning should
            # have similar input and output vectors anyway; tying saves
            # V*d parameters (1.6M here, ~13% of the model) and usually helps
            # small models.
            self.lm_head.weight = self.wte.weight

        if cfg.pos_encoding == "rope":
            cos, sin = build_rope_cache(cfg.block_size, cfg.head_dim, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """GPT-2 initialisation.

        * All Linear/Embedding weights ~ N(0, 0.02), biases zero.
        * Projections that write *into* the residual stream (attention out
          and MLP out) are scaled down by 1/sqrt(2 * n_layer). Each of the
          2 * n_layer sub-layers adds its output to the residual stream; if
          each addition had unit variance the stream's variance would grow
          linearly with depth. The scaling keeps the sum ~ O(1) at init.
        """
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "RESIDUAL_PROJ", False):
                std = 0.02 / math.sqrt(2 * self.config.n_layer)
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------ #
    def num_params(self) -> dict[str, int]:
        """Parameter counts. Tied weights are counted once (``parameters()`` dedupes them)."""
        total = sum(p.numel() for p in self.parameters())
        embedding = self.wte.weight.numel() + (self.wpe.weight.numel() if self.wpe is not None else 0)
        return {"total": total, "embedding": embedding, "non_embedding": total - embedding}

    def new_kv_cache(self) -> KVCache:
        return KVCache(self.config.n_layer, self.config.block_size)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        last_only: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run the model.

        Args:
            idx: Token ids, shape (B, T).
            targets: Optional next-token targets (B, T). If given, the mean
                cross-entropy is returned too; -1 entries are ignored.
            kv_cache: If given, ``idx`` is treated as the continuation of
                the cached positions and the cache is extended in place.
            last_only: Only compute logits for the final position (enough for
                sampling, and avoids a (B, T, V) matmul).

        Returns:
            ``(logits, loss)``; ``loss`` is None without targets.
        """
        B, T = idx.shape
        past = kv_cache.pos if kv_cache is not None else 0
        if past + T > self.config.block_size:
            raise ValueError(f"sequence length {past + T} exceeds block_size {self.config.block_size}")

        x = self.wte(idx)  # (B, T, C)
        if self.wpe is not None:
            pos = torch.arange(past, past + T, device=idx.device)
            x = x + self.wpe(pos)  # broadcast over batch
        x = self.drop(x)

        rope = None
        if self.rope_cos is not None:
            rope = (self.rope_cos[past : past + T], self.rope_sin[past : past + T])

        for i, block in enumerate(self.blocks):
            x = block(x, rope=rope, kv_cache=kv_cache, layer_idx=i)
        if kv_cache is not None:
            kv_cache.advance(T)

        x = self.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            # Cross-entropy in fp32: log-softmax over thousands of classes
            # loses precision in fp16.
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
            return logits, loss

        if last_only:
            x = x[:, -1:, :]
        return self.lm_head(x), None

    # ------------------------------------------------------------------ #
    def configure_optimizer(
        self,
        weight_decay: float,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        device_type: str,
    ) -> torch.optim.AdamW:
        """AdamW with weight decay on 2-D weight matrices only.

        Decay pulls weights towards zero, which regularises the matmul weights
        and embeddings. Biases and LayerNorm gains are 1-D: decaying them
        brings no regularisation benefit and can hurt (decaying a LayerNorm
        gain towards 0 fights the normalisation), so they're excluded.
        """
        params = {name: p for name, p in self.named_parameters() if p.requires_grad}
        decay = [p for p in params.values() if p.dim() >= 2]
        no_decay = [p for p in params.values() if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        n_decay = sum(p.numel() for p in decay)
        n_no_decay = sum(p.numel() for p in no_decay)
        print(f"[optim] decayed: {len(decay)} tensors / {n_decay:,} params; "
              f"not decayed: {len(no_decay)} tensors / {n_no_decay:,} params")
        # The fused CUDA kernel updates all parameters in one launch instead of
        # one per tensor; noticeably faster for models with many small tensors.
        use_fused = device_type == "cuda"
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=use_fused)
