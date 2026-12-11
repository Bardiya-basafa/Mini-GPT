"""Memory-mapped token dataset and the random-window batch sampler.

``train.bin`` / ``val.bin`` are flat arrays of uint16 token ids: every story
is preceded by ``<|endoftext|>``, so the files read
``EOT story1 EOT story2 ...``. uint16 is enough for vocabularies up to
65,535 and halves the disk/RAM size compared with int32.

``np.memmap`` maps the file into virtual memory without reading it; the OS
pages in only the windows we touch. A multi-GB corpus costs almost no RAM,
and opening it is instant.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch


class TokenDataset:
    """Random ``(input, target)`` windows from a tokenized split.

    Windows are drawn at uniformly random offsets, with no notion of epochs
    or document boundaries. That's the nanoGPT approach: simple, and over
    hundreds of millions of tokens it's statistically equivalent to
    shuffling. A window may span several stories; the EOT separators teach
    the model where one story ends and the next begins.
    """

    def __init__(self, data_dir: str | Path, split: str):
        self.data_dir = Path(data_dir)
        self.split = split
        path = self.data_dir / f"{split}.bin"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python -m data.prepare --vocab_size <V>` first "
                f"(or point data.dir at the right directory)."
            )
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        meta_path = self.data_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self,
        batch_size: int,
        block_size: int,
        rng: np.random.Generator,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``batch_size`` windows of ``block_size + 1`` tokens.

        Returns ``x = window[:-1]`` and ``y = window[1:]``: the target at
        position t is the token at t+1, so a single forward pass trains all
        ``block_size`` next-token predictions at once.

        ``rng`` is passed in (not global) so the trainer can save and restore
        its state and a resumed run sees exactly the batches an uninterrupted
        run would have seen.
        """
        max_start = len(self.data) - block_size - 1
        if max_start <= 0:
            raise ValueError(f"{self.split} split has {len(self.data)} tokens, need > {block_size + 1}")
        starts = rng.integers(0, max_start + 1, size=batch_size)
        # One fancy-indexing gather (B, T+1) instead of a Python loop of slices.
        offsets = starts[:, None] + np.arange(block_size + 1)[None, :]
        window = torch.from_numpy(self.data[offsets].astype(np.int64))
        x, y = window[:, :-1], window[:, 1:]
        device = torch.device(device)
        if device.type == "cuda":
            # Pinned host memory allows an asynchronous copy, so the transfer
            # overlaps with GPU work that's already queued.
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y

    def iter_sequential(self, block_size: int, batch_size: int, max_tokens: Optional[int] = None):
        """Yield non-overlapping ``(x, y)`` windows covering the split in order.

        Used for full-validation evaluation: every token (except the very
        first) is predicted exactly once. That gives an exact, deterministic
        loss instead of a random-batch estimate.
        """
        n = len(self.data) - 1
        if max_tokens is not None:
            n = min(n, max_tokens)
        n_windows = n // block_size
        for b0 in range(0, n_windows, batch_size):
            b1 = min(b0 + batch_size, n_windows)
            starts = np.arange(b0, b1) * block_size
            offsets = starts[:, None] + np.arange(block_size + 1)[None, :]
            window = torch.from_numpy(self.data[offsets].astype(np.int64))
            yield window[:, :-1], window[:, 1:]
