"""Where data, runs and results live.

Locations come from environment variables so the same configs work on a
laptop and on Colab. On Colab the notebook sets:

* ``MINIGPT_DATA``    -> ``/content/data`` (fast local disk; memmapped
  random reads from Google Drive are far too slow for training)
* ``MINIGPT_RUNS``    -> ``/content/drive/MyDrive/mini-gpt/runs`` (on Drive,
  so checkpoints survive a disconnect)
* ``MINIGPT_RESULTS`` -> ``/content/drive/MyDrive/mini-gpt/results``

The variables are read on every call, not at import time, so tests and
notebooks can change them while running.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    """Root directory holding tokenized datasets (``tinystories_v{V}/``)."""
    return Path(os.environ.get("MINIGPT_DATA", REPO_ROOT / "workdir" / "data"))


def runs_root() -> Path:
    """Root directory holding training runs (checkpoints + logs)."""
    return Path(os.environ.get("MINIGPT_RUNS", REPO_ROOT / "workdir" / "runs"))


def results_root() -> Path:
    """Root directory for evaluation outputs (plots, tables, samples)."""
    return Path(os.environ.get("MINIGPT_RESULTS", REPO_ROOT / "results"))


def dataset_dir(vocab_size: int) -> Path:
    """Default directory of the TinyStories dataset tokenized with a ``vocab_size`` tokenizer."""
    return data_root() / f"tinystories_v{vocab_size}"
