"""Loss-curve plots for single runs and ablation groups (matplotlib, PNG).

Style choices:
* Fixed categorical colour order (blue, orange, aqua). It was checked for
  colour-vision-deficiency separation, so the same slot always means the
  same position in a group.
* Every line also carries a direct label at its end, so colour is never the
  only cue, and a legend is always present for >= 2 series.
* One y-axis per panel. Loss (nats/token) and bits-per-byte go in separate
  panels, never a dual axis.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless: works on Colab and CI without a display
import matplotlib.pyplot as plt  # noqa: E402

from utils.logging_utils import read_csv_columns  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


def _style(ax, xlabel: str, ylabel: str, title: Optional[str] = None) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")


def _ema(values: list[float], alpha: float = 0.1) -> list[float]:
    """Exponential moving average to make noisy train-loss curves readable."""
    out, m = [], None
    for v in values:
        m = v if m is None else alpha * v + (1 - alpha) * m
        out.append(m)
    return out


def _end_label(ax, x: list[float], y: list[float], text: str) -> None:
    if x:
        ax.annotate(text, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK_2)


def plot_run_curves(run_dir: str | Path, out_path: str | Path, title: str = "Training curves") -> Optional[Path]:
    """Train loss (EMA-smoothed) and validation loss vs tokens seen, for one run."""
    run_dir = Path(run_dir)
    tr = read_csv_columns(run_dir / "train_log.csv", ["tokens", "loss"])
    ev = read_csv_columns(run_dir / "eval_log.csv", ["tokens", "val_loss"])
    if not tr["tokens"] and not ev["tokens"]:
        print(f"[plot] no logs in {run_dir}; skipping")
        return None

    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    tx = [t / 1e6 for t in tr["tokens"]]
    ty = _ema(tr["loss"])
    vx = [t / 1e6 for t in ev["tokens"]]
    ax.plot(tx, ty, color=SERIES[0], linewidth=2, label="train (EMA)")
    ax.plot(vx, ev["val_loss"], color=SERIES[1], linewidth=2, marker="o", markersize=4, label="validation")
    if ty:
        _end_label(ax, tx, ty, f"{ty[-1]:.3f}")
    if vx:
        _end_label(ax, vx, ev["val_loss"], f"{ev['val_loss'][-1]:.3f}")
    # The step-0 loss (~ln V) would squash the interesting part of the curve.
    later = [v for v in ty[len(ty) // 20:] + ev["val_loss"][1:]]
    if later:
        ax.set_ylim(min(later) * 0.95, max(later) * 1.05)
    _style(ax, "tokens seen (millions)", "cross-entropy loss (nats/token)", title)
    ax.legend(frameon=False, labelcolor=INK_2, loc="upper right")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def plot_group(
    runs: list[dict],
    out_path: str | Path,
    title: str,
) -> Optional[Path]:
    """Compare several runs on shared axes.

    Args:
        runs: dicts with ``label``, ``run_dir`` and ``bytes_per_token`` (the
            validation set's UTF-8 bytes / tokens ratio for that run's tokenizer).
        out_path: PNG destination.
        title: Figure title.

    Left panel: validation loss in nats/token. Right panel: the same curve in
    bits per byte (``loss / ln 2 / bytes_per_token``), the only one of the
    two that is comparable across tokenizers.
    """
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    any_data = False
    lows_l, lows_r, highs_l, highs_r = [], [], [], []
    for i, r in enumerate(runs):
        ev = read_csv_columns(Path(r["run_dir"]) / "eval_log.csv", ["tokens", "val_loss"])
        if not ev["tokens"]:
            continue
        any_data = True
        color = SERIES[i % len(SERIES)]
        x = [t / 1e6 for t in ev["tokens"]]
        y = ev["val_loss"]
        bpb = [v / math.log(2) / r["bytes_per_token"] for v in y]
        ax_l.plot(x, y, color=color, linewidth=2, label=r["label"])
        ax_r.plot(x, bpb, color=color, linewidth=2, label=r["label"])
        _end_label(ax_l, x, y, f"{r['label']} {y[-1]:.3f}")
        _end_label(ax_r, x, bpb, f"{r['label']} {bpb[-1]:.3f}")
        # Skip the step-0 point (~ln V) when setting the y-range.
        lows_l.append(min(y[1:] or y)); highs_l.append(max(y[1:] or y))
        lows_r.append(min(bpb[1:] or bpb)); highs_r.append(max(bpb[1:] or bpb))
    if not any_data:
        plt.close(fig)
        print(f"[plot] no eval logs for {title}; skipping")
        return None
    ax_l.set_ylim(min(lows_l) * 0.97, min(max(highs_l), min(lows_l) * 2.0))
    ax_r.set_ylim(min(lows_r) * 0.97, min(max(highs_r), min(lows_r) * 2.0))
    _style(ax_l, "tokens seen (millions)", "validation loss (nats/token)")
    _style(ax_r, "tokens seen (millions)", "validation bits per byte")
    for ax in (ax_l, ax_r):
        ax.legend(frameon=False, labelcolor=INK_2, loc="upper right")
        ax.margins(x=0.15)  # room for the end labels
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out_path
