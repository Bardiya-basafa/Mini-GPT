"""Data sampler and exact checkpoint/resume."""

from __future__ import annotations

import numpy as np
import torch

from data.dataset import TokenDataset
from train import Trainer, get_lr
from utils.config import Config, DataConfig, TrainConfig
from tests.conftest import tiny_config


def test_batch_targets_are_shifted_inputs(tiny_dataset):
    ds = TokenDataset(tiny_dataset, "train")
    x, y = ds.get_batch(8, 16, np.random.default_rng(0))
    assert x.shape == y.shape == (8, 16) and x.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_sequential_iterator_covers_split(tiny_dataset):
    ds = TokenDataset(tiny_dataset, "val")
    n = sum(y.numel() for _, y in ds.iter_sequential(block_size=16, batch_size=7))
    assert n == (len(ds) - 1) // 16 * 16


def test_lr_schedule():
    tc = TrainConfig(lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)
    assert abs(get_lr(0, tc) - 1e-4) < 1e-12
    assert abs(get_lr(9, tc) - 1e-3) < 1e-12
    assert abs(get_lr(100, tc) - 1e-4) < 1e-12
    lrs = [get_lr(s, tc) for s in range(10, 100)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))  # monotone cosine decay


def _cfg(data_dir, out_dir) -> Config:
    return Config(
        run_name="test",
        out_dir=str(out_dir),
        data=DataConfig(vocab_size=64, dir=str(data_dir)),
        model=tiny_config(block_size=16, dropout=0.1),  # dropout on: exercises the torch RNG restore
        train=TrainConfig(batch_size=4, grad_accum_steps=2, max_steps=20, warmup_steps=5,
                          lr=1e-3, min_lr=1e-4, eval_interval=10, eval_iters=2,
                          log_interval=5, ckpt_interval=10, dtype="float32", seed=0),
    )


def _params(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def test_checkpoint_roundtrip_restores_state(tiny_dataset, tmp_path):
    cfg = _cfg(tiny_dataset, tmp_path / "run")
    t1 = Trainer(cfg, device="cpu")
    t1.train(stop_after=10)
    rng_after_t1 = torch.get_rng_state()
    t2 = Trainer(cfg, device="cpu")  # resumes automatically from ckpt_latest.pt
    assert t2.resumed and t2.step == t1.step == 10
    assert t2.tokens_seen == t1.tokens_seen
    for k, v in t1.model.state_dict().items():
        assert torch.equal(v, t2.model.state_dict()[k]), k
    s1, s2 = t1.optimizer.state_dict()["state"], t2.optimizer.state_dict()["state"]
    for pid in s1:
        for name in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(s1[pid][name], s2[pid][name])
    assert t1.data_rng.bit_generator.state == t2.data_rng.bit_generator.state
    # Building t2 re-seeded and consumed the torch RNG; loading must have restored it.
    assert torch.equal(torch.get_rng_state(), rng_after_t1)


def test_resumed_training_equals_uninterrupted(tiny_dataset, tmp_path):
    """Train 20 steps straight vs 10 steps + "crash" + resume for 10: weights must be bit-identical."""
    straight = Trainer(_cfg(tiny_dataset, tmp_path / "a"), device="cpu")
    straight.train()
    final_a = _params(straight.model)

    cfg_b = _cfg(tiny_dataset, tmp_path / "b")
    Trainer(cfg_b, device="cpu").train(stop_after=10)
    resumed = Trainer(cfg_b, device="cpu")
    assert resumed.step == 10
    resumed.train()
    final_b = _params(resumed.model)

    for k in final_a:
        assert torch.equal(final_a[k], final_b[k]), f"mismatch in {k}"
    # Logs were truncated and continued without duplicate steps.
    import csv
    steps = [int(r["step"]) for r in csv.DictReader(open(tmp_path / "b" / "train_log.csv"))]
    assert steps == sorted(set(steps)) and steps[-1] == 20


def test_finished_run_is_skipped(tiny_dataset, tmp_path):
    cfg = _cfg(tiny_dataset, tmp_path / "run")
    Trainer(cfg, device="cpu").train()
    again = Trainer(cfg, device="cpu")
    before = _params(again.model)
    again.train()
    after = _params(again.model)
    assert again.step == 20 and all(torch.equal(before[k], after[k]) for k in before)
