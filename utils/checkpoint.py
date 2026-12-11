"""Saving and loading checkpoints.

A training checkpoint holds everything needed to continue *exactly* where
training stopped:

* model weights, optimizer state (Adam moments) and GradScaler state
* the step counter, tokens seen, cumulative training time, best val loss
* every random number generator: Python, NumPy, torch CPU, torch CUDA, and
  the data sampler's own generator, so the resumed run draws the same
  batches and dropout masks as an uninterrupted one
* the full config, so inference scripts can rebuild the model without the
  YAML file
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

from bpe import ByteBPETokenizer
from model.gpt import GPT
from utils.config import Config, config_from_checkpoint_dict

CKPT_NAME = "ckpt_latest.pt"


def atomic_torch_save(obj, path: Path) -> None:
    """Write to a temp file, then rename.

    If Colab disconnects mid-write, the previous checkpoint is still intact:
    ``os.replace`` is atomic, so ``path`` holds either the old file or the
    complete new one, never a truncated mix.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> dict:
    # Load to CPU: RNG states must be CPU tensors, and the trainer moves
    # weights/optimizer state to the right device itself. weights_only=False
    # because the checkpoint also holds plain Python objects (config dict,
    # NumPy RNG state). Only load checkpoints you created yourself.
    return torch.load(path, map_location="cpu", weights_only=False)


def find_checkpoint(run_dir: Path) -> Optional[Path]:
    p = Path(run_dir) / CKPT_NAME
    return p if p.exists() else None


def load_model_for_inference(
    run_dir: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[GPT, ByteBPETokenizer, Config, dict]:
    """Load the latest checkpoint of a run for sampling/evaluation.

    Returns:
        (model in eval mode, tokenizer, config, checkpoint metadata without
        the large state dicts).
    """
    run_dir = Path(run_dir)
    ckpt_path = find_checkpoint(run_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"no checkpoint found in {run_dir}; train the model first")
    ckpt = load_checkpoint(ckpt_path)
    cfg = config_from_checkpoint_dict(ckpt["config"])
    model = GPT(cfg.model)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    tok_path = run_dir / "tokenizer.json"
    if not tok_path.exists():
        tok_path = cfg.data_dir / "tokenizer.json"
    tokenizer = ByteBPETokenizer.load(tok_path)

    meta = {k: v for k, v in ckpt.items() if k not in ("model", "optimizer", "scaler", "rng")}
    return model, tokenizer, cfg, meta
