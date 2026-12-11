"""CSV metric logging that survives resumes, plus optional Weights & Biases."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional


class CSVLogger:
    """Append rows to a CSV file with a fixed set of columns.

    On resume from a checkpoint at step S, rows with ``step > S`` were
    logged after that checkpoint and then lost in the crash; they'll be
    logged again, so :meth:`truncate_after` deletes them first to keep the
    curves free of duplicate steps.
    """

    def __init__(self, path: str | Path, fieldnames: list[str]):
        self.path = Path(path)
        self.fieldnames = fieldnames
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def log(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore").writerow(row)

    def truncate_after(self, step: int) -> None:
        rows = read_csv(self.path)
        kept = [r for r in rows if int(float(r["step"])) <= step]
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(kept)


def read_csv(path: str | Path) -> list[dict]:
    """Read a CSV into a list of dicts (numbers stay strings)."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_csv_columns(path: str | Path, columns: list[str]) -> dict[str, list[float]]:
    """Read selected numeric columns, skipping rows where any of them is empty."""
    out = {c: [] for c in columns}
    for r in read_csv(path):
        if all(r.get(c) not in (None, "") for c in columns):
            for c in columns:
                out[c].append(float(r[c]))
    return out


class WandbLogger:
    """Thin optional wrapper: every method is a no-op when W&B is disabled or unavailable."""

    def __init__(self, enabled: bool, project: str, run_name: str, config: dict,
                 run_dir: Path, run_id: Optional[str] = None):
        self.run = None
        if not enabled:
            return
        try:
            import wandb
        except ImportError:
            print("[wandb] not installed; continuing without it (pip install wandb)")
            return
        # resume="allow" with a stored id continues the same W&B run after a
        # Colab disconnect instead of starting a new one.
        self.run = wandb.init(project=project, name=run_name, config=config, dir=str(run_dir),
                              id=run_id, resume="allow")

    @property
    def run_id(self) -> Optional[str]:
        return self.run.id if self.run is not None else None

    def log(self, metrics: dict, step: int) -> None:
        if self.run is not None:
            self.run.log(metrics, step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
