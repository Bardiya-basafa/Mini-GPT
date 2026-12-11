"""Experiment configuration: typed dataclasses loaded from YAML files.

Each run is described by one YAML file with four sections::

    run_name: main
    data:  {vocab_size: 4096}
    model: {n_layer: 6, n_head: 6, n_embd: 384, block_size: 256, ...}
    train: {batch_size: 64, max_steps: 10000, lr: 1.0e-3, ...}

Two features keep the ablation configs short:

* ``inherit: other.yaml`` (path relative to the file) loads another config
  first and deep-merges this file on top, so an ablation config only states
  what it changes.
* Command-line overrides ``--set train.max_steps=100 model.n_layer=4`` are
  applied last. Values are parsed as YAML, so ``true``/``1e-3``/``null``
  get the right types.

Unknown keys are an error, so a typo like ``n_layers`` fails loudly instead
of being silently ignored.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from model.config import GPTConfig
from utils.paths import dataset_dir, runs_root


@dataclass
class DataConfig:
    vocab_size: int = 4096
    dir: Optional[str] = None  # default: $MINIGPT_DATA/tinystories_v{vocab_size}


@dataclass
class TrainConfig:
    # Batch: tokens per optimizer step = batch_size * grad_accum_steps * block_size.
    batch_size: int = 64
    grad_accum_steps: int = 2
    max_steps: int = 10000
    # Optimizer
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 500
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    # Precision / speed
    dtype: str = "float16"  # float16 | bfloat16 | float32 (CPU always uses float32)
    compile: bool = False
    # Bookkeeping
    eval_interval: int = 500
    eval_iters: int = 40
    log_interval: int = 20
    ckpt_interval: int = 500
    seed: int = 1337
    wandb: bool = False
    wandb_project: str = "mini-gpt"


@dataclass
class Config:
    run_name: str = "main"
    out_dir: Optional[str] = None  # default: $MINIGPT_RUNS/{run_name}
    data: DataConfig = field(default_factory=DataConfig)
    model: GPTConfig = field(default_factory=GPTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # -------------------------------------------------------------- #
    @property
    def data_dir(self) -> Path:
        return Path(self.data.dir) if self.data.dir else dataset_dir(self.data.vocab_size)

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) if self.out_dir else runs_root() / self.run_name

    @property
    def tokens_per_step(self) -> int:
        return self.train.batch_size * self.train.grad_accum_steps * self.model.block_size

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        d = copy.deepcopy(d)
        d.pop("inherit", None)
        _check_keys(d, cls, "")
        data = DataConfig(**_section(d, "data", DataConfig))
        model_d = _section(d, "model", GPTConfig)
        # The model's vocabulary is defined by the dataset's tokenizer; state
        # it once (in `data`) so the two can't disagree.
        if "vocab_size" in model_d and model_d["vocab_size"] != data.vocab_size:
            raise ValueError("model.vocab_size must match data.vocab_size (set only data.vocab_size)")
        model_d["vocab_size"] = data.vocab_size
        return cls(
            run_name=d.get("run_name", "main"),
            out_dir=d.get("out_dir"),
            data=data,
            model=GPTConfig(**model_d),
            train=TrainConfig(**_section(d, "train", TrainConfig)),
        )


def _section(d: dict, name: str, klass) -> dict:
    sec = d.get(name) or {}
    _check_keys(sec, klass, name + ".")
    return sec


def _check_keys(d: dict, klass, prefix: str) -> None:
    allowed = {f.name for f in dataclasses.fields(klass)}
    unknown = set(d) - allowed
    if unknown:
        raise KeyError(f"unknown config key(s): {sorted(prefix + k for k in unknown)}; "
                       f"allowed: {sorted(allowed)}")


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml_with_inherit(path: str | Path, _seen: Optional[set] = None) -> dict:
    """Load a YAML config, recursively resolving ``inherit:``."""
    path = Path(path).resolve()
    _seen = _seen or set()
    if path in _seen:
        raise ValueError(f"circular inherit involving {path}")
    _seen.add(path)
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("inherit", None)
    if parent is not None:
        base = load_yaml_with_inherit(path.parent / parent, _seen)
        raw = _deep_merge(base, raw)
    return raw


def apply_overrides(d: dict, overrides: Iterable[str]) -> dict:
    """Apply ``section.key=value`` overrides (value parsed as YAML)."""
    d = copy.deepcopy(d)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        key, value = item.split("=", 1)
        node = d
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return d


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Config:
    """Load a config file, resolve inheritance, apply overrides and validate."""
    return Config.from_dict(apply_overrides(load_yaml_with_inherit(path), overrides))


def config_from_checkpoint_dict(d: dict[str, Any]) -> Config:
    """Rebuild a :class:`Config` from the dict stored inside a checkpoint."""
    return Config.from_dict(d)
