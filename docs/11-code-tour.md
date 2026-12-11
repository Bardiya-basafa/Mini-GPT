# 11 · Code tour

> **In one sentence:** a guided walk through every file: what it's for, its most important
> functions, how the files call each other, and recipes for common changes.

[← Previous](10-hands-on-colab-guide.md) · [Index](README.md) · [Next: Troubleshooting & FAQ →](12-troubleshooting-and-faq.md)

---

## 11.1 The map

```text
mini-gpt/
├── bpe/              ✂️  tokenizer (chapter 3)
├── data/             📦  download + tokenize + batch sampling (chapter 7)
├── model/            🧠  the Transformer and text generation (chapters 4-6, 8)
├── utils/            🧰  configs, paths, checkpoints, logging, plots
├── configs/          ⚙️  YAML files describing each experiment
├── tests/            ✅  automatic checks (pytest)
├── notebooks/        📓  the Colab notebook
├── docs/             📖  this tutorial
├── results/          📊  outputs you publish
├── train.py          🏋️  training (chapter 7)
├── sample.py         ✍️  generate stories (chapter 8)
├── evaluate.py       📏  metrics, samples, KV-cache benchmark (chapter 9)
├── run_ablations.py  🧪  all experiments + plots + table (chapter 9)
└── llm_judge.py      🧑‍⚖️  optional AI grading (chapter 9)
```

**Rule of the project:** all logic lives in `.py` files; the notebook only calls scripts. Each
top-level script is a command-line program (`python X.py --help` lists its options).

## 11.2 How the pieces connect

```mermaid
flowchart TD
    subgraph scripts["Command-line scripts"]
        PREP["data/prepare.py"]
        TRAIN["train.py"]
        SAMPLE["sample.py"]
        EVAL["evaluate.py"]
        ABL["run_ablations.py"]
        JUDGE["llm_judge.py"]
    end
    subgraph lib["Library code"]
        TOK["bpe/tokenizer.py<br/>ByteBPETokenizer"]
        DS["data/dataset.py<br/>TokenDataset"]
        GPT["model/gpt.py<br/>GPT, KVCache"]
        GEN["model/generate.py<br/>generate, sample_next_token"]
        CFG["utils/config.py<br/>load_config"]
        CK["utils/checkpoint.py"]
        PLOT["utils/plotting.py"]
    end
    PREP --> TOK
    TRAIN --> CFG
    TRAIN --> DS
    TRAIN --> GPT
    TRAIN --> CK
    SAMPLE --> CK
    SAMPLE --> GEN
    EVAL --> SAMPLE
    EVAL --> DS
    EVAL --> GEN
    EVAL --> PLOT
    ABL -->|runs as subprocesses| PREP
    ABL -->|runs as subprocesses| TRAIN
    ABL -->|runs as subprocesses| EVAL
    ABL --> PLOT
    JUDGE -->|reads samples.jsonl| EVAL
    CK --> GPT
    CK --> TOK
    GEN --> GPT
```

## 11.3 File by file

### `bpe/tokenizer.py`: the tokenizer

| Name | Purpose |
|---|---|
| `GPT2_SPLIT_PATTERN` | the pre-tokenization regex (chapter 3.6) |
| `ByteBPETokenizer.train(texts, vocab_size)` | learns merges: counts unique chunks, then repeatedly merges the most frequent pair (heap + index) |
| `._bpe(chunk_bytes)` | applies merges to one chunk, lowest merge id first |
| `.encode_ordinary(text)` | text → ids, with the per-chunk cache; special tokens treated as text |
| `.encode(text, allowed_special="all")` | like above, but turns `<\|endoftext\|>` into its id |
| `.decode(ids)` | ids → text |
| `.save(path)` / `ByteBPETokenizer.load(path)` | JSON with the ordered merge list |

`bpe/compare_hf.py` trains Hugging Face's tokenizer on the same sample and writes the comparison
table.

### `data/prepare.py` and `data/dataset.py`: data

| Name | Purpose |
|---|---|
| `load_tinystories()` | downloads the dataset with Hugging Face `datasets` |
| `sample_texts_by_size(split, mb)` | random stories until N megabytes (tokenizer training data) |
| `_encode_batch(texts)` | runs in worker processes: `[EOT] + tokens` per story, as uint16 |
| `encode_split(...)` | runs workers in parallel, streams results into `train.bin` / `val.bin` |
| `copy_dataset`, `is_complete` | Drive backup / restore |
| `TokenDataset(data_dir, split)` | opens a `.bin` file as a memory map |
| `TokenDataset.get_batch(B, T, rng, device)` | random windows → `(x, y)` shifted by one |
| `TokenDataset.iter_sequential(T, B)` | back-to-back windows over the whole split (exact evaluation) |

### `model/`: the network

| Name | Purpose |
|---|---|
| `config.py: GPTConfig` | all architecture settings (layers, heads, width, ...) with validation |
| `gpt.py: KVCache` | preallocated key/value storage for fast generation |
| `gpt.py: build_rope_cache`, `apply_rope` | RoPE tables and rotation |
| `gpt.py: CausalSelfAttention` | multi-head attention, manual or SDPA, with causal mask and cache support |
| `gpt.py: MLP`, `Block` | feed-forward network; pre-LN block |
| `gpt.py: GPT` | embeddings → blocks → LayerNorm → LM head; `_init_weights`, `num_params`, `configure_optimizer`, `forward` |
| `generate.py: sample_next_token` | greedy / temperature / top-k / top-p |
| `generate.py: generate` | the generation loop, with or without KV cache |
| `generate.py: benchmark_kv_cache` | timing + identical-output check |

`GPT.forward(idx, targets=None, kv_cache=None, last_only=False)` returns `(logits, loss)`.
`loss` is only computed when `targets` are given.

### `train.py`: training

| Name | Purpose |
|---|---|
| `get_lr(step, tc)` | warmup + cosine schedule |
| `Trainer.__init__` | precision setup, seeds, datasets, model, optimizer, **automatic resume**, logging |
| `Trainer.train_step()` | one optimizer step with gradient accumulation, fp16 scaling, clipping |
| `Trainer.estimate_loss()` | train/val loss on fixed batches |
| `Trainer.train(stop_after=None)` | the main loop: step, log, evaluate, checkpoint |
| `Trainer.state_dict()` / `load_checkpoint()` | everything needed for exact resume |
| `Trainer.write_summary()` | `summary.json` at the end |

### `utils/`: helpers

| File | Purpose |
|---|---|
| `config.py` | `DataConfig`, `TrainConfig`, `Config`; `load_config(path, overrides)` handles `inherit:` and `--set` |
| `paths.py` | where data/runs/results go, controlled by `MINIGPT_DATA`, `MINIGPT_RUNS`, `MINIGPT_RESULTS` |
| `checkpoint.py` | `atomic_torch_save`, `load_model_for_inference(run_dir)` (used by sample/evaluate) |
| `logging_utils.py` | `CSVLogger` (with `truncate_after` for resume), optional `WandbLogger` |
| `plotting.py` | `plot_run_curves` (one run), `plot_group` (ablation figures) |
| `update_readme.py` | fills the README's result sections from `results/` |

## 11.4 The life of one training step, across files

```mermaid
sequenceDiagram
    participant T as train.py (Trainer)
    participant D as data/dataset.py
    participant G as model/gpt.py
    participant L as utils/logging_utils.py
    participant C as utils/checkpoint.py
    T->>T: get_lr(step) → set learning rate
    T->>D: get_batch(64, 256, data_rng)
    D-->>T: x, y on the GPU
    T->>G: GPT.forward(x, y) under fp16 autocast
    G-->>T: logits, loss
    T->>T: scaler.scale(loss).backward(), ×2 micro-batches
    T->>T: unscale, clip to 1.0, optimizer step
    alt every 20 steps
        T->>L: train_log.csv row
    end
    alt every 500 steps
        T->>T: estimate_loss() → eval_log.csv
        T->>C: atomic_torch_save(state_dict)
    end
```

## 11.5 Configs: how experiments are described

```yaml
# configs/ablations/pos_rope.yaml (the whole file!)
inherit: base.yaml          # start from the ablation base (which inherits main.yaml)
run_name: abl_pos_rope      # its own folder in runs/
model:
  pos_encoding: rope        # the ONE change
```

- `inherit:` loads another file first, then applies this file's values on top.
- Unknown keys are an **error** (a typo like `n_layers` fails loudly instead of being silently
  ignored).
- Any value can be changed from the command line:
  `python train.py --config configs/main.yaml --set train.max_steps=500 model.dropout=0.1`

## 11.6 Recipes: common changes

**Train a bigger model**
```bash
cp configs/main.yaml configs/big.yaml
# edit configs/big.yaml: run_name: big, n_layer: 8, n_embd: 512, n_head: 8
python train.py --config configs/big.yaml
```
Keep `n_embd` divisible by `n_head`. If you run out of GPU memory, lower `batch_size` and raise
`grad_accum_steps` by the same factor (tokens per step stay the same).

**Use RoPE in the main model:** set `pos_encoding: rope` in your config (with a new
`run_name`, because a checkpoint can't be resumed with a different architecture).

**Change the evaluation prompts:** edit [`configs/eval_prompts.yaml`](../configs/eval_prompts.yaml)
and re-run `evaluate.py`. No retraining needed.

**Add a new ablation:** create `configs/ablations/my_idea.yaml` (`inherit: base.yaml`, a new
`run_name`, your change), then add it to a group in
[`configs/ablations/groups.yaml`](../configs/ablations/groups.yaml):
```yaml
my_group:
  title: "My idea"
  runs:
    - {label: "baseline", config: size_12m.yaml}
    - {label: "my idea", config: my_idea.yaml}
```
and run `python run_ablations.py --groups my_group`.

**Use a different dataset:** change `load_tinystories()` in
[`data/prepare.py`](../data/prepare.py) to return your own train/validation splits (any Hugging
Face dataset with a `text` column works), write it to a new folder with `--out_dir`, and set
`data.dir` in your config to that folder.

**Run a quick smoke test of everything without touching your real runs:**
```bash
MINIGPT_RUNS=/tmp/smoke/runs MINIGPT_RESULTS=/tmp/smoke/results \
  python run_ablations.py --set train.max_steps=50
```

## 11.7 The tests

```bash
python -m pytest            # all 61 tests, CPU, ~10 seconds
python -m pytest tests/test_model.py -v     # one file, verbose
```

| File | Checks |
|---|---|
| `test_tokenizer.py` | exact round trip on random Unicode, special tokens, save/load, trainer = brute-force BPE |
| `test_model.py` | shapes, causality, initial loss ≈ ln V, can overfit one batch, manual = SDPA, parameter formula |
| `test_generation.py` | KV cache = full forward, greedy identical with and without cache, top-k/top-p, EOS stop |
| `test_data_and_checkpoint.py` | x/y shift, LR schedule, checkpoint restores identical state, resume = uninterrupted |
| `test_config.py` | every config loads, inheritance, overrides, typo detection |

Tests use tiny models and fake data (`tests/conftest.py`), so they need no GPU and no download.
Run them after every change you make.

---

[← Previous](10-hands-on-colab-guide.md) · [Index](README.md) · [Next: Troubleshooting & FAQ →](12-troubleshooting-and-faq.md)
