"""Run every ablation, then plot each group and build the summary table.

Usage::

    python run_ablations.py                          # everything (resumable: rerun after a disconnect)
    python run_ablations.py --groups pos_encoding    # one group
    python run_ablations.py --skip_train             # only (re)build plots + table from existing runs
    # quick smoke test of the whole pipeline; use separate dirs so the
    # 50-step runs aren't later "resumed" by the real ones:
    MINIGPT_RUNS=/tmp/smoke/runs MINIGPT_RESULTS=/tmp/smoke/results python run_ablations.py --set train.max_steps=50

What it does:

1. Reads ``configs/ablations/groups.yaml``. Configs that share a
   ``run_name`` (the baseline appears in all four groups) are trained once.
2. Prepares the extra tokenized datasets the vocabulary ablation needs
   (1024 and 8192). To save time these use only the first
   ``--prepare_max_train_stories`` stories; at 65M tokens per run that is
   still more data than a run consumes, so no run repeats data.
3. Trains each run with ``train.py`` in a subprocess (fresh process = GPU
   memory fully released between runs). Finished runs are skipped, and an
   interrupted one resumes from its checkpoint.
4. Evaluates each run on the full validation split (loss, ppl, BPB).
5. Writes ``results/ablations/<group>.png`` and ``summary.{md,csv,json}``.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

from data.prepare import is_complete
from utils.config import load_config
from utils.paths import REPO_ROOT, results_root
from utils.plotting import plot_group

ABL_DIR = REPO_ROOT / "configs" / "ablations"


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", default="all", help="Comma-separated group names from groups.yaml, or 'all'")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Overrides applied to every run")
    p.add_argument("--compile", action="store_true", help="Use torch.compile for every run")
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--no_auto_prepare", action="store_true")
    p.add_argument("--prepare_max_train_stories", type=int, default=600_000)
    p.add_argument("--data_backup_dir", default=None, help="Passed to data.prepare --backup_dir")
    p.add_argument("--out_dir", default=None, help="Default: $MINIGPT_RESULTS/ablations")
    args = p.parse_args()

    groups = yaml.safe_load((ABL_DIR / "groups.yaml").read_text())
    if args.groups != "all":
        wanted = args.groups.split(",")
        missing = set(wanted) - set(groups)
        if missing:
            raise SystemExit(f"unknown groups {missing}; available: {list(groups)}")
        groups = {k: groups[k] for k in wanted}
    out_dir = Path(args.out_dir) if args.out_dir else results_root() / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = list(args.set) + (["train.compile=true"] if args.compile else [])

    # ---- 1. Resolve configs, dedupe by run_name --------------------------
    unique: dict[str, tuple[Path, object]] = {}
    for g in groups.values():
        for r in g["runs"]:
            path = ABL_DIR / r["config"]
            cfg = load_config(path, overrides)
            r["cfg"], r["path"] = cfg, path
            if cfg.run_name in unique:
                if unique[cfg.run_name][1].to_dict() != cfg.to_dict():
                    raise SystemExit(f"configs sharing run_name {cfg.run_name} differ: {path}")
            else:
                unique[cfg.run_name] = (path, cfg)
    budgets = {c.tokens_per_step * c.train.max_steps for _, c in unique.values()}
    print(f"[ablations] {len(unique)} unique runs: {list(unique)}")
    print(f"[ablations] token budget per run: {sorted(budgets)}")
    if len(budgets) != 1:
        print("[ablations] WARNING: runs have different token budgets")

    # ---- 2. Datasets ------------------------------------------------------
    if not args.no_auto_prepare and not args.skip_train:
        for vocab in sorted({c.data.vocab_size for _, c in unique.values()}):
            cfg = next(c for _, c in unique.values() if c.data.vocab_size == vocab)
            if is_complete(cfg.data_dir):
                continue
            cmd = [sys.executable, "-m", "data.prepare", "--vocab_size", str(vocab),
                   "--max_train_stories", str(args.prepare_max_train_stories), "--out_dir", str(cfg.data_dir)]
            if args.data_backup_dir:
                cmd += ["--backup_dir", args.data_backup_dir]
            run(cmd)

    # ---- 3 & 4. Train + evaluate -------------------------------------------
    set_args = ["--set", *overrides] if overrides else []
    for name, (path, cfg) in unique.items():
        if not args.skip_train:
            run([sys.executable, "train.py", "--config", str(path), *set_args])
        metrics_path = out_dir / "runs" / name / "metrics.json"
        if not args.skip_eval and (cfg.run_dir / "ckpt_latest.pt").exists():
            fresh = metrics_path.exists() and json.loads(metrics_path.read_text()).get("step") == cfg.train.max_steps
            if not fresh:
                run([sys.executable, "evaluate.py", "--config", str(path), *set_args,
                     "--out_dir", str(metrics_path.parent), "--skip_generations", "--skip_kv_benchmark"])

    # ---- 5. Plots + table ----------------------------------------------------
    rows = []
    for gname, g in groups.items():
        plot_runs = []
        for r in g["runs"]:
            cfg = r["cfg"]
            meta_path = cfg.data_dir / "meta.json"
            metrics_path = out_dir / "runs" / cfg.run_name / "metrics.json"
            m = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            bpt = m.get("bytes_per_token")
            if bpt is None and meta_path.exists():
                val = json.loads(meta_path.read_text())["splits"]["val"]
                bpt = val["n_bytes"] / val["n_tokens"]
            if bpt is not None:
                plot_runs.append({"label": r["label"], "run_dir": cfg.run_dir, "bytes_per_token": bpt})
            n = m.get("num_params", {})
            rows.append({
                "group": gname,
                "label": r["label"],
                "run_name": cfg.run_name,
                "params_M": round(n["total"] / 1e6, 2) if n else None,
                "tokens_M": round(m["tokens_seen"] / 1e6, 1) if m else None,
                "val_loss": round(m["val_loss"], 4) if m else None,
                "val_ppl": round(m["val_perplexity"], 2) if m else None,
                "val_bpb": round(m["val_bits_per_byte"], 4) if m.get("val_bits_per_byte") else None,
                "train_min": round(m["train_time_s"] / 60, 1) if m.get("train_time_s") else None,
                "tok_per_s_k": round(m["median_tokens_per_sec"] / 1e3, 1) if m.get("median_tokens_per_sec") else None,
            })
        if plot_runs:
            png = plot_group(plot_runs, out_dir / f"{gname}.png", title=f"Ablation: {g['title']}")
            if png:
                print(f"[ablations] plot -> {png}")

    fields = list(rows[0].keys())
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2))

    fmt = lambda v: "–" if v is None else str(v)  # noqa: E731
    md = ["| Group | Run | Params (M) | Tokens (M) | Val loss | Val PPL | Val BPB | Train time (min) | Throughput (k tok/s) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {groups[r['group']]['title']} | {r['label']} | {fmt(r['params_M'])} | {fmt(r['tokens_M'])} | "
                  f"{fmt(r['val_loss'])} | {fmt(r['val_ppl'])} | {fmt(r['val_bpb'])} | {fmt(r['train_min'])} | "
                  f"{fmt(r['tok_per_s_k'])} |")
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))
    print(f"\n[ablations] table -> {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
