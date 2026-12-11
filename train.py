"""Train a GPT language model on tokenized TinyStories.

Usage::

    python train.py --config configs/main.yaml
    python train.py --config configs/main.yaml --set train.max_steps=200 train.compile=true
    python train.py --config configs/main.yaml --wandb

Training resumes automatically: if ``<run_dir>/ckpt_latest.pt`` exists, the
model, optimizer, gradient scaler, step counter and every RNG are restored,
and training continues exactly where it stopped. After a Colab disconnect,
just run the same command again.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

from data.dataset import TokenDataset
from model.gpt import GPT
from utils.checkpoint import CKPT_NAME, atomic_torch_save, load_checkpoint
from utils.config import Config, TrainConfig, load_config
from utils.logging_utils import CSVLogger, WandbLogger

TRAIN_LOG_FIELDS = ["step", "tokens", "loss", "lr", "grad_norm", "tokens_per_sec", "gpu_mem_mb", "elapsed_s"]
EVAL_LOG_FIELDS = ["step", "tokens", "train_loss", "val_loss", "elapsed_s"]


def get_lr(step: int, tc: TrainConfig) -> float:
    """Linear warmup, then cosine decay from ``lr`` to ``min_lr`` at ``max_steps``.

    Warmup: early on, Adam's second-moment estimates are poor and gradients
    are large and noisy, so a full-size step can push the model somewhere bad
    early in training. Ramping the LR up over the first few hundred steps
    avoids that.

    Cosine decay: large steps early for fast progress, small steps at the end
    to settle into a minimum. Finishing at ``min_lr`` (not 0) is the usual
    GPT-style choice.
    """
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    if step >= tc.max_steps:
        return tc.min_lr
    progress = (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 -> 0
    return tc.min_lr + coeff * (tc.lr - tc.min_lr)


def make_grad_scaler(enabled: bool):
    """GradScaler across PyTorch versions (``torch.amp`` from 2.3, ``torch.cuda.amp`` before)."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


class Trainer:
    """Owns the model, optimizer, data and bookkeeping for one training run."""

    def __init__(self, cfg: Config, device: Optional[str] = None, resume: bool = True):
        self.cfg = cfg
        tc = cfg.train
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.run_dir = cfg.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # ---- Precision ----------------------------------------------------
        # fp16 autocast runs matmuls in half precision on the T4's tensor
        # cores (~4-8x the fp32 throughput) and keeps reductions such as
        # softmax/LayerNorm in fp32. fp16 has a narrow exponent range, so
        # small gradients would underflow to zero: the GradScaler multiplies
        # the loss by a large factor before backward and divides the
        # gradients back before the optimizer step (skipping steps with
        # inf/NaN). bf16 doesn't need the scaler, but the T4 (Turing) has no
        # bf16 tensor cores, so fp16 is the right choice there.
        dtype = tc.dtype if self.device.type == "cuda" else "float32"
        if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            print("[train] bf16 not supported on this GPU; falling back to fp16")
            dtype = "float16"
        self.dtype = dtype
        ptdtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        self.autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=ptdtype) if dtype != "float32" else nullcontext()
        )
        self.scaler = make_grad_scaler(enabled=(dtype == "float16"))
        if self.device.type == "cuda":
            # No effect on a T4 (no TF32), but speeds up fp32 matmuls on Ampere+.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # ---- Reproducibility --------------------------------------------------
        random.seed(tc.seed)
        np.random.seed(tc.seed)
        torch.manual_seed(tc.seed)
        # The batch sampler has its own generator so its state can be saved
        # and restored on its own.
        self.data_rng = np.random.default_rng(tc.seed)

        # ---- Data ---------------------------------------------------------
        self.train_ds = TokenDataset(cfg.data_dir, "train")
        self.val_ds = TokenDataset(cfg.data_dir, "val")
        meta_vocab = self.train_ds.meta.get("vocab_size")
        if meta_vocab is not None and meta_vocab != cfg.data.vocab_size:
            raise ValueError(f"dataset in {cfg.data_dir} has vocab_size={meta_vocab}, "
                             f"config says {cfg.data.vocab_size}")

        # ---- Model & optimizer --------------------------------------------
        self.model = GPT(cfg.model).to(self.device)
        self.num_params = self.model.num_params()
        self.optimizer = self.model.configure_optimizer(
            tc.weight_decay, tc.lr, (tc.beta1, tc.beta2), tc.eps, self.device.type
        )

        # ---- Training state (overwritten on resume) ----------------------
        self.step = 0
        self.tokens_seen = 0
        self.train_time_prev = 0.0  # seconds spent in earlier sessions
        self.best_val_loss = float("inf")
        self.wandb_run_id: Optional[str] = None
        self.resumed = False
        self._session_start = time.time()

        ckpt_path = self.run_dir / CKPT_NAME
        if resume and ckpt_path.exists():
            self.load_checkpoint(ckpt_path)

        # torch.compile fuses kernels (big win for LayerNorm/GELU/elementwise
        # ops). It's applied *after* loading so state-dict keys stay plain;
        # we keep `self.model` (uncompiled) for saving.
        self.train_model = torch.compile(self.model) if tc.compile else self.model

        # ---- Logging ------------------------------------------------------
        self.train_log = CSVLogger(self.run_dir / "train_log.csv", TRAIN_LOG_FIELDS)
        self.eval_log = CSVLogger(self.run_dir / "eval_log.csv", EVAL_LOG_FIELDS)
        if self.resumed:
            self.train_log.truncate_after(self.step)
            self.eval_log.truncate_after(self.step)
        self.wandb = WandbLogger(tc.wandb, tc.wandb_project, cfg.run_name, cfg.to_dict(),
                                 self.run_dir, self.wandb_run_id)
        self.wandb_run_id = self.wandb.run_id or self.wandb_run_id

        # Keep a copy of the resolved config and tokenizer next to the
        # checkpoints so the run directory is self-contained.
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        tok_src = cfg.data_dir / "tokenizer.json"
        if tok_src.exists() and not (self.run_dir / "tokenizer.json").exists():
            shutil.copyfile(tok_src, self.run_dir / "tokenizer.json")

        self._print_header()

    # ------------------------------------------------------------------ #
    def _print_header(self) -> None:
        cfg, tc, n = self.cfg, self.cfg.train, self.num_params
        total_tokens = cfg.tokens_per_step * tc.max_steps
        print(f"[train] run: {cfg.run_name}  ->  {self.run_dir}")
        print(f"[train] device={self.device} dtype={self.dtype} compile={tc.compile}")
        print(f"[train] parameters: {n['total']:,} total "
              f"({n['embedding']:,} embedding, {n['non_embedding']:,} non-embedding)")
        print(f"[train] tokens/step={cfg.tokens_per_step:,} "
              f"(batch {tc.batch_size} x accum {tc.grad_accum_steps} x ctx {cfg.model.block_size}); "
              f"budget={total_tokens / 1e6:.1f}M tokens over {tc.max_steps:,} steps")
        print(f"[train] train set: {len(self.train_ds) / 1e6:.1f}M tokens "
              f"(~{total_tokens / max(1, len(self.train_ds)):.2f} epochs)")
        if self.resumed:
            print(f"[train] RESUMED from step {self.step:,} ({self.tokens_seen / 1e6:.1f}M tokens seen)")

    @property
    def train_time(self) -> float:
        return self.train_time_prev + (time.time() - self._session_start)

    # ------------------------------------------------------------------ #
    # Checkpointing
    # ------------------------------------------------------------------ #
    def state_dict(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "train_time": self.train_time,
            "best_val_loss": self.best_val_loss,
            "finished": self.step >= self.cfg.train.max_steps,
            "wandb_run_id": self.wandb_run_id,
            "config": self.cfg.to_dict(),
            "num_params": self.num_params,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "data": self.data_rng.bit_generator.state,
            },
        }

    def save_checkpoint(self, path: Optional[Path] = None) -> Path:
        path = Path(path) if path else self.run_dir / CKPT_NAME
        atomic_torch_save(self.state_dict(), path)
        return path

    def load_checkpoint(self, path: Path) -> None:
        ckpt = load_checkpoint(path)
        if ckpt["config"]["model"] != self.cfg.to_dict()["model"]:
            raise ValueError(
                f"checkpoint {path} was trained with a different model config; "
                f"use a new run_name or delete the old run directory"
            )
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])  # moves state to the params' device
        if ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        self.step = ckpt["step"]
        self.tokens_seen = ckpt["tokens_seen"]
        self.train_time_prev = ckpt["train_time"]
        self.best_val_loss = ckpt["best_val_loss"]
        self.wandb_run_id = ckpt.get("wandb_run_id")
        rng = ckpt["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        self.data_rng.bit_generator.state = rng["data"]
        self.resumed = True

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def estimate_loss(self) -> dict[str, float]:
        """Mean loss over ``eval_iters`` batches per split.

        A fresh, fixed-seed generator is used every time, so every evaluation
        sees the *same* batches. That removes sampling noise from the
        curve and leaves the training RNG untouched.
        """
        tc = self.cfg.train
        self.train_model.eval()
        out = {}
        for split, ds in (("train", self.train_ds), ("val", self.val_ds)):
            rng = np.random.default_rng(12345)
            losses = torch.zeros(tc.eval_iters)
            for i in range(tc.eval_iters):
                x, y = ds.get_batch(tc.batch_size, self.cfg.model.block_size, rng, self.device)
                with self.autocast_ctx:
                    _, loss = self.train_model(x, y)
                losses[i] = loss.item()
            out[split] = losses.mean().item()
        self.train_model.train()
        return out

    def _evaluate_and_log(self) -> dict[str, float]:
        losses = self.estimate_loss()
        self.best_val_loss = min(self.best_val_loss, losses["val"])
        self.eval_log.log({"step": self.step, "tokens": self.tokens_seen, "train_loss": losses["train"],
                           "val_loss": losses["val"], "elapsed_s": round(self.train_time, 1)})
        self.wandb.log({"eval/train_loss": losses["train"], "eval/val_loss": losses["val"]}, self.step)
        print(f"[eval] step {self.step:>6,} | train {losses['train']:.4f} | val {losses['val']:.4f} "
              f"| ppl {math.exp(losses['val']):.2f}")
        return losses

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train_step(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        """One optimizer step (with gradient accumulation). Returns (loss, grad_norm, lr)."""
        tc = self.cfg.train
        lr = get_lr(self.step, tc)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        loss_accum = torch.zeros((), device=self.device)
        for _ in range(tc.grad_accum_steps):
            x, y = self.train_ds.get_batch(tc.batch_size, self.cfg.model.block_size, self.data_rng, self.device)
            with self.autocast_ctx:
                _, loss = self.train_model(x, y)
            # Gradient accumulation: gradients from k micro-batches add up in
            # .grad; dividing each loss by k makes the sum equal the gradient
            # of the mean loss over the big batch, i.e. the same update as
            # one k-times-larger batch that wouldn't fit in memory.
            loss = loss / tc.grad_accum_steps
            self.scaler.scale(loss).backward()
            loss_accum += loss.detach()

        if tc.grad_clip > 0:
            # Unscale first so the clipping threshold applies to the true
            # gradients, not the loss-scaled ones.
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), tc.grad_clip)
        else:
            grad_norm = torch.tensor(float("nan"))
        self.scaler.step(self.optimizer)  # skipped automatically if grads are inf/NaN
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)

        self.step += 1
        self.tokens_seen += self.cfg.tokens_per_step
        return loss_accum, grad_norm, lr

    def train(self, stop_after: Optional[int] = None) -> dict:
        """Run until ``max_steps``. ``stop_after`` simulates an interruption (used in tests)."""
        tc = self.cfg.train
        if self.step >= tc.max_steps:
            print(f"[train] already finished ({self.step:,}/{tc.max_steps:,} steps); nothing to do.")
            return self.write_summary()

        if self.step == 0:
            self._evaluate_and_log()  # loss at init should be ~ln(vocab_size)

        self.train_model.train()
        window_start, window_tokens = time.time(), 0
        while self.step < tc.max_steps:
            loss, grad_norm, lr = self.train_step()
            window_tokens += self.cfg.tokens_per_step

            if self.step % tc.log_interval == 0 or self.step == tc.max_steps:
                loss_val = loss.item()  # .item() syncs with the GPU, so only on log steps
                dt = time.time() - window_start
                tok_per_sec = window_tokens / max(dt, 1e-9)
                mem = torch.cuda.max_memory_allocated() / 2**20 if self.device.type == "cuda" else 0.0
                row = {"step": self.step, "tokens": self.tokens_seen, "loss": round(loss_val, 5),
                       "lr": lr, "grad_norm": round(float(grad_norm), 4),
                       "tokens_per_sec": round(tok_per_sec), "gpu_mem_mb": round(mem),
                       "elapsed_s": round(self.train_time, 1)}
                self.train_log.log(row)
                self.wandb.log({"train/loss": loss_val, "train/lr": lr, "train/grad_norm": float(grad_norm),
                                "perf/tokens_per_sec": tok_per_sec, "perf/gpu_mem_mb": mem}, self.step)
                print(f"[train] step {self.step:>6,}/{tc.max_steps:,} | loss {loss_val:.4f} | lr {lr:.2e} "
                      f"| gnorm {float(grad_norm):.2f} | {tok_per_sec / 1e3:.1f}k tok/s | mem {mem:.0f}MB")
                window_start, window_tokens = time.time(), 0

            did_io = False
            if self.step % tc.eval_interval == 0 or self.step == tc.max_steps:
                self._evaluate_and_log()
                did_io = True
            if self.step % tc.ckpt_interval == 0 or self.step == tc.max_steps:
                path = self.save_checkpoint()
                print(f"[ckpt] saved step {self.step:,} -> {path}")
                did_io = True
            if did_io:
                # Leave eval/checkpoint time out of the throughput measurement.
                window_start, window_tokens = time.time(), 0

            if stop_after is not None and self.step >= stop_after:
                print(f"[train] stopping early at step {self.step} (stop_after={stop_after})")
                return {}

        summary = self.write_summary()
        self.wandb.finish()
        return summary

    def write_summary(self) -> dict:
        """Write ``summary.json`` with the final numbers for the README / ablation table."""
        from utils.logging_utils import read_csv_columns

        tps = read_csv_columns(self.run_dir / "train_log.csv", ["tokens_per_sec"])["tokens_per_sec"]
        evals = read_csv_columns(self.run_dir / "eval_log.csv", ["val_loss"])["val_loss"]
        summary = {
            "run_name": self.cfg.run_name,
            "num_params": self.num_params,
            "steps": self.step,
            "tokens_seen": self.tokens_seen,
            "train_time_s": round(self.train_time, 1),
            "final_val_loss": evals[-1] if evals else None,
            "best_val_loss": self.best_val_loss,
            "median_tokens_per_sec": float(np.median(tps)) if tps else None,
            "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if self.device.type == "cuda" else None,
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="Config overrides, e.g. train.max_steps=100 model.dropout=0.1")
    p.add_argument("--compile", action="store_true", help="Shortcut for --set train.compile=true")
    p.add_argument("--wandb", action="store_true", help="Shortcut for --set train.wandb=true")
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    args = p.parse_args()

    overrides = list(args.set)
    if args.compile:
        overrides.append("train.compile=true")
    if args.wandb:
        overrides.append("train.wandb=true")
    cfg = load_config(args.config, overrides)
    trainer = Trainer(cfg, device=args.device)
    summary = trainer.train()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
