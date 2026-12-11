"""Model hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Architecture of the decoder-only Transformer.

    The defaults are the main ~12.3M-parameter model: 6 layers, 6 heads,
    384-dim residual stream, 256-token context.
    """

    vocab_size: int = 4096
    block_size: int = 256  # maximum context length
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    mlp_ratio: int = 4  # hidden width of the MLP = mlp_ratio * n_embd
    dropout: float = 0.0
    bias: bool = True  # biases in Linear layers and LayerNorms (GPT-2 style)
    pos_encoding: str = "learned"  # "learned" (absolute, GPT-2) or "rope"
    rope_base: float = 10000.0
    tie_weights: bool = True  # share the token embedding with the LM head
    attn_impl: str = "sdpa"  # "manual" (explicit softmax(QK^T)V) or "sdpa"

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd={self.n_embd} must be divisible by n_head={self.n_head}")
        if self.pos_encoding not in ("learned", "rope"):
            raise ValueError(f"pos_encoding must be 'learned' or 'rope', got {self.pos_encoding!r}")
        if self.attn_impl not in ("manual", "sdpa"):
            raise ValueError(f"attn_impl must be 'manual' or 'sdpa', got {self.attn_impl!r}")
        if self.pos_encoding == "rope" and (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("RoPE needs an even head dimension")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head
