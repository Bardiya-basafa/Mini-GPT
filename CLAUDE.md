# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A small GPT-style language model built from scratch in PyTorch (byte-level BPE tokenizer, decoder-only Transformer, KV cache, fp16 training, eval/ablation suite), trained on TinyStories and designed to run on a free Colab T4. No pretrained weights or `transformers` model classes — the HF `tokenizers`/`datasets` packages are used only as a benchmark baseline and to download data.

## Commands

```bash
pip install -r requirements.txt
python -m pytest                                   # full suite, CPU, ~10 s (pytest.ini sets testpaths=tests, pythonpath=.)
python -m pytest tests/test_model.py::test_name    # single test
python -m pytest -k causal                          # by keyword

python -m data.prepare --vocab_size 4096           # download TinyStories, train tokenizer, write train/val.bin
python -m bpe.compare_hf --vocab_size 4096         # tokenizer benchmark vs HF tokenizers
python train.py --config configs/main.yaml         # resumes automatically from <run_dir>/ckpt_latest.pt
python train.py --config configs/main.yaml --set train.max_steps=200 model.n_layer=4 --compile
python sample.py --config configs/main.yaml --prompt "Once upon a time" --top_p 0.9
python evaluate.py --config configs/main.yaml      # val loss/PPL/BPB, fixed-prompt samples, KV-cache benchmark
python llm_judge.py --samples results/main/samples.jsonl   # optional; needs `anthropic` + ANTHROPIC_API_KEY
python run_ablations.py [--groups pos_encoding] [--skip_train]
python -m utils.update_readme                      # fill README result tables from results/
python course/check_coverage.py                    # verify course notebooks still show every source line
```

Quick smoke run of the ablation pipeline without touching real outputs:
`MINIGPT_RUNS=/tmp/smoke/runs MINIGPT_RESULTS=/tmp/smoke/results python run_ablations.py --set train.max_steps=50`

Modules under packages (`data`, `bpe`, `utils`) are run with `python -m ...` from the repo root; there is no package install step.

## Architecture

**Pipeline:** `data/prepare.py` → `$MINIGPT_DATA/tinystories_v{V}/` (`tokenizer.json`, `train.bin`/`val.bin` as uint16 memmaps of `EOT story EOT story ...`, and `meta.json`, written last as the "done" marker) → `data/dataset.py` `TokenDataset` samples random `(x, y=x shifted by 1)` windows → `train.py` `Trainer` → `$MINIGPT_RUNS/{run_name}/ckpt_latest.pt` + CSV logs → `sample.py` / `evaluate.py` load via `utils.checkpoint.load_model_for_inference` → `$MINIGPT_RESULTS/{run_name}/` → `utils/update_readme.py` rewrites README sections between `<!-- BEGIN:name -->` / `<!-- END:name -->` markers.

**Paths** (`utils/paths.py`): all locations come from env vars `MINIGPT_DATA` (default `workdir/data`), `MINIGPT_RUNS` (default `workdir/runs`), `MINIGPT_RESULTS` (default `results/`). They are read on every call, not at import, so tests/notebooks can redirect them at runtime. `workdir/`, `*.bin`, `*.pt` are gitignored.

**Config system** (`utils/config.py`): YAML → typed dataclasses `Config{run_name, out_dir, data: DataConfig, model: GPTConfig, train: TrainConfig}`. `GPTConfig` lives in `model/config.py`.
- `inherit: other.yaml` (relative path) deep-merges a parent config; ablation configs in `configs/ablations/` inherit `base.yaml` and state only their diff. `course/configs/toy.yaml` inherits `configs/main.yaml`.
- `--set section.key=value` overrides are YAML-parsed and applied last.
- Unknown keys raise — adding a hyperparameter means adding a dataclass field.
- Vocab size is set only in `data.vocab_size`; it is copied into `model.vocab_size` (setting a mismatching `model.vocab_size` is an error). It also selects the dataset directory.
- The full config dict is stored inside each checkpoint, so inference scripts can rebuild the model from `--run_dir` alone.

**Model** (`model/gpt.py`): pre-LN blocks, `attn_impl: sdpa | manual` (tests assert they match), `pos_encoding: learned | rope`, optional weight tying, GPT-2 init, `KVCache` for generation (tests assert identical greedy output with/without cache, including chunked prefill). The README's closed-form parameter count (`12d² + 13d` per block) is checked by tests — keep them in sync if the architecture changes. `model/generate.py` holds sampling (greedy/temperature/top-k/top-p) and the KV-cache benchmark.

**Exact resume:** checkpoints are written atomically and hold model, optimizer, GradScaler, step/tokens/time, and every RNG (Python, NumPy, torch CPU/CUDA, and the dataset sampler's generator). A test asserts that 10 steps + resume + 10 steps is bit-identical to 20 straight steps, and finished runs are skipped. Any change to training-loop state or randomness must preserve this.

**Ablations** (`run_ablations.py`): reads `configs/ablations/groups.yaml`; configs sharing a `run_name` (the baseline appears in every group) are trained once; all runs use an equal token budget (warns otherwise). Outputs `results/ablations/<group>.png` and `summary.{md,csv,json}`.

**Tests** (`tests/conftest.py`): `make_model(**overrides)` builds a deterministic tiny GPT (V=64, T=32, 2 layers); `tiny_dataset` writes random `.bin` + `meta.json` in the same layout `data.prepare` produces. Tests must stay CPU-only and fast.

## Course and docs coupling

`course/lessons/*.ipynb` display project source with hard-coded line ranges, e.g. `show("bpe/tokenizer.py", 55, 72)` and `show_cell("notebooks/run_on_colab.ipynb", 3)`, and the course README lists per-lesson line ranges. **Editing any `.py`, config YAML, `requirements.txt`, `.gitignore`, `pytest.ini`, or the Colab notebook shifts these ranges.** After such edits, run `python course/check_coverage.py` (it reports lines no lesson shows) and update the affected `show(...)` calls. Course notebooks write scratch output to `course/_work/` via `course.helpers.use_workspace()`.

`docs/` is a 12-chapter beginner tutorial (including `11-code-tour.md`); `docs/make_figures.py` regenerates its figures. The README is the main project write-up — keep its architecture table, commands and test table consistent with code changes.
