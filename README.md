# Mini-GPT from Scratch

A small GPT-style language model, **built from first principles in PyTorch**: byte-level BPE
tokenizer, decoder-only Transformer, KV-cache generation, mixed-precision training and an
evaluation/ablation suite. It is trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
to write short, coherent children's stories, and everything runs on a **free Google Colab T4**.

No pretrained weights and no `transformers` model classes are used. The tokenizer, attention,
positional encodings, sampling, training loop and checkpointing are all implemented here.

```text
Once upon a time, there was a little girl named Lily. She loved to ⟶ (the model continues the story)
```

**Highlights**

- **Tokenizer from scratch:** GPT-2-style byte-level BPE with regex pre-tokenization, incremental
  merge training (heap + inverted index), cached multi-process encoding, special tokens, and a
  benchmark against Hugging Face `tokenizers`.
- **Transformer from scratch:** pre-LN blocks, manual causal attention *and* an SDPA path (tested
  to match), learned or **RoPE** positions, weight tying, GPT-2 init, **KV cache** (tested to
  produce identical greedy output).
- **Built for Colab:** fp16 autocast + GradScaler, gradient accumulation, optional `torch.compile`,
  and **exact resume** after a disconnect (model, optimizer, scaler, step and every RNG; a test
  checks that the resumed weights are bit-identical).
- **Evaluation done properly:** validation loss, perplexity and **bits per byte** (comparable
  across vocabularies), fixed prompts × decoding strategies, optional LLM-as-judge.
- **Four ablations** at an equal token budget: model size, vocabulary size, RoPE vs learned
  positions, weight tying.
- **61 unit tests** that run on CPU in ~10 s.

> 📖 **New to all this? Read the [beginner-friendly tutorial](docs/README.md).** Twelve short,
> illustrated chapters take you from "what is a language model?" through tokenization,
> attention, training and evaluation, to a click-by-click Colab guide and a tour of the code. No
> prior machine-learning knowledge needed.
>
> 🧸 **Want to learn by doing?** The [hands-on course](course/README.md) walks through **every
> line of every file** in runnable notebooks (23 lessons that run on a laptop CPU), plus 16 short
> tutorials on the tools used (Python from zero, NumPy, PyTorch, git, Colab, pytest, ...).

---

## Contents

1. [Motivation](#motivation)
2. [Architecture](#architecture)
3. [Quick start (Colab)](#quick-start-colab)
4. [Running locally](#running-locally)
5. [Repository structure](#repository-structure)
6. [Design decisions](#design-decisions)
7. [Results](#results)
8. [Ablation study](#ablation-study)
9. [Tests](#tests)
10. [Limitations and next steps](#limitations-and-next-steps)
11. [References](#references)

---

## Motivation

Large language models are usually used as black boxes behind an API or a `from_pretrained` call.
The goal of this project is to understand every component by building it: how text becomes
token ids, why attention needs a causal mask, why pre-LN and scaled initialization make deep
residual networks trainable, what a KV cache actually saves, and how to measure a language model
fairly. TinyStories (Eldan & Li, 2023) makes this possible on a tiny budget: its synthetic
stories use a 3-4-year-old's vocabulary, so models with only ~10M parameters can learn to
produce grammatical, mostly coherent text, something that takes far larger models on web text.

---

## Architecture

```mermaid
flowchart TD
    subgraph DATA["Data pipeline"]
        A["TinyStories<br/>(HF datasets)"] --> B["Byte-level BPE training<br/>64 MB sample, vocab 4096"]
        B --> C["Parallel encoding<br/>EOT story EOT story ..."]
        C --> D[("train.bin / val.bin<br/>uint16 memmap")]
    end

    subgraph MODEL["GPT (decoder-only Transformer)"]
        E["Token embedding (V × d)"] --> F{"Positional encoding"}
        F -->|learned| G["+ position embedding (T × d)"]
        F -->|RoPE| H["rotate q, k inside attention"]
        G --> I
        H --> I
        I["N × pre-LN block<br/>x = x + Attn(LN(x))<br/>x = x + MLP(LN(x))"] --> J["Final LayerNorm"]
        J --> K["LM head (tied to token embedding)"]
        K --> L["softmax → next-token distribution"]
    end

    subgraph BLOCK["Inside one block"]
        M["LayerNorm"] --> N["Causal multi-head self-attention<br/>(manual or SDPA, optional KV cache)"]
        N --> O(("+"))
        O --> P["LayerNorm"] --> Q["MLP: Linear d→4d, GELU, Linear 4d→d"]
        Q --> R(("+"))
    end

    D -->|"random (x, y = x shifted by 1) windows"| E
    L --> S["Sampling: greedy / temperature / top-k / top-p"]
```

| | Main model |
|---|---|
| Layers / heads / width | 6 / 6 / 384 (head dim 64) |
| Context length | 256 tokens |
| Vocabulary | 4,096 (byte-level BPE, incl. `<\|endoftext\|>`) |
| MLP | 4× expansion, GELU (tanh approx.) |
| Positional encoding | learned absolute (RoPE as an option) |
| Weight tying | yes |
| **Parameters** | **12,318,720** total (1,671,168 embedding + 10,647,552 non-embedding) |

Per block, the parameter count is `12d² + 13d` (QKV `3d²+3d`, output `d²+d`, MLP `8d²+5d`,
two LayerNorms `4d`). The test suite checks this closed form against the model.

---

## Quick start (Colab)

1. Push this repository to your GitHub account.
2. Open `notebooks/run_on_colab.ipynb` in Colab (`File → Open notebook → GitHub`) and select
   **Runtime → Change runtime type → T4 GPU**.
3. In cell 1.3, set `REPO_URL` to your repository.
4. **Run all.** The notebook mounts Drive, installs requirements, runs the tests, prepares the
   data, trains, samples, evaluates and shows the plots. Ablations and the LLM judge are opt-in
   switches.
5. If the session disconnects, re-run the setup cells and then the interrupted cell. Training
   continues from the last checkpoint on Drive.
6. The last cell copies the results into `results/`, fills this README's tables
   (`python -m utils.update_readme`) and downloads a zip you can commit.

| Stage | Approx. time on a T4 |
|---|---|
| Data preparation (first time) | 20-30 min (afterwards ~1 min, restored from Drive) |
| Tokenizer comparison | ~5 min |
| Main training (328M tokens) | ~1-2 h (exact throughput is logged as tokens/s) |
| Evaluation | ~5 min |
| All ablations (7 runs × 65.5M tokens) | ~1.5-2.5 h, splittable per group |

---

## Running locally

```bash
pip install -r requirements.txt
python -m pytest                                        # 61 tests, CPU, ~10 s

python -m data.prepare --vocab_size 4096                # download, train tokenizer, tokenize
python -m bpe.compare_hf --vocab_size 4096              # tokenizer benchmark vs HF tokenizers
python train.py --config configs/main.yaml              # train (resumes automatically)
python train.py --config configs/main.yaml --set train.max_steps=200 --compile   # overrides
python sample.py --config configs/main.yaml --prompt "Once upon a time" --top_p 0.9
python evaluate.py --config configs/main.yaml           # metrics, samples, KV-cache benchmark
python llm_judge.py --samples results/main/samples.jsonl  # optional, needs ANTHROPIC_API_KEY
python run_ablations.py                                 # all ablations + plots + table
python -m utils.update_readme                           # fill README tables from results/
```

Paths are controlled by environment variables: `MINIGPT_DATA` (tokenized data, default
`workdir/data`), `MINIGPT_RUNS` (checkpoints/logs, default `workdir/runs`) and `MINIGPT_RESULTS`
(default `results/`).

---

## Repository structure

```text
mini-gpt/
├── bpe/
│   ├── tokenizer.py        # ByteBPETokenizer: train / encode / decode / save / load
│   └── compare_hf.py       # benchmark vs Hugging Face tokenizers
├── data/
│   ├── prepare.py          # TinyStories → tokenizer → train.bin / val.bin (+ Drive backup)
│   └── dataset.py          # uint16 memmap dataset, random-window batch sampler
├── model/
│   ├── config.py           # GPTConfig
│   ├── gpt.py              # attention, RoPE, MLP, blocks, GPT, KV cache, optimizer groups
│   └── generate.py         # greedy / temperature / top-k / top-p, KV-cache benchmark
├── utils/
│   ├── config.py           # YAML configs with inheritance + CLI overrides, validated
│   ├── checkpoint.py       # atomic checkpoints, inference loading
│   ├── logging_utils.py    # resumable CSV logs, optional W&B
│   ├── plotting.py         # loss curves, ablation plots
│   ├── paths.py            # env-var controlled data/run/result locations
│   └── update_readme.py    # fills README result sections
├── configs/
│   ├── main.yaml           # main ~12.3M model
│   ├── eval_prompts.yaml   # 10 fixed prompts + decoding settings
│   └── ablations/          # base.yaml, one config per run, groups.yaml
├── tests/                  # pytest suite (tokenizer, model, generation, data, checkpoint, config)
├── notebooks/
│   └── run_on_colab.ipynb  # end-to-end Colab runner
├── docs/                   # beginner tutorial (12 chapters + glossary), figures, make_figures.py
├── course/                 # hands-on course: lessons/ (every line, runnable), tools/ (tool tutorials)
├── results/                # plots, tables, samples (filled after running)
├── train.py  sample.py  evaluate.py  run_ablations.py  llm_judge.py
├── requirements.txt  pytest.ini  LICENSE  README.md
```

---

## Design decisions

### Tokenizer

| Decision | Why |
|---|---|
| **Byte-level BPE** with a 256-byte base vocabulary | Any string can be encoded (no `<unk>`), and decoding is lossless. Same scheme as GPT-2. |
| **GPT-2 regex pre-tokenization** | Merges never cross word/punctuation/whitespace boundaries, so the vocabulary isn't wasted on `dog.`, `dog,` and `dog!` as separate tokens. |
| **Vocabulary 4096** (default) | TinyStories has a tiny vocabulary: with 4k tokens almost every common word is a single token, while the embedding matrix stays small (1.6M params vs 19M for GPT-2's 50k vocabulary at d=384). The vocabulary ablation tests this choice. |
| **Training on unique chunks + incremental pair counts + lazy heap** | Naive BPE recounts every pair after every merge: O(merges × corpus). We count each unique pre-token once, keep an inverted index pair → words, update only words containing the merged pair, and find the best pair with a lazy max-heap. Merges are verified identical to a brute-force implementation in the tests. |
| **Per-chunk encode cache + multiprocessing** | Children's stories reuse the same few thousand words, so after a warm-up nearly every chunk is a cache hit. Encoding becomes a regex pass plus dict lookups, parallelised over CPU cores. |
| **Train the tokenizer on 64 MB of the training split only** | Merge statistics converge long before 2 GB. Never touching validation keeps evaluation honest. |
| `<\|endoftext\|>` **before every story** | Acts as a document separator in training and as the BOS token at generation time, so the model learns how stories begin. |

### Data

- **uint16 memmap files.** Vocabularies ≤ 65,535 fit in 2 bytes (half of int32). Memory mapping
  lets the OS load only the windows we sample, so a ~1 GB corpus costs almost no RAM.
- **Random windows, no epochs.** Each batch picks random offsets (nanoGPT style). With hundreds of
  millions of tokens this is statistically equivalent to shuffling and needs no index files.
- **Data on local disk, checkpoints on Drive.** Random reads through the Drive FUSE mount are slow,
  so the dataset is restored from a Drive backup to local disk at the start of a session.

### Model

| Decision | Why |
|---|---|
| **Pre-LayerNorm** | The residual stream stays an identity path, so gradients flow and training is stable without the long warmup post-LN needs (Xiong et al., 2020). |
| **GPT-2 init**: N(0, 0.02) and residual projections scaled by 1/√(2·n_layer) | Every block adds two outputs to the residual stream. Scaling keeps the stream's variance from growing with depth at init. The test suite checks that the initial loss ≈ ln(V), i.e. near-uniform predictions. |
| **Weight tying** | Saves V·d parameters (1.57M ≈ 13% of the model) and usually helps small models: input and output embeddings should share semantic structure. Ablated. |
| **Learned positions by default, RoPE optional** | Learned absolute embeddings are GPT-2's choice and the simplest to understand. RoPE encodes *relative* position directly in the attention scores and is what modern LLMs use. Ablated. |
| **SDPA by default, manual attention kept** | `F.scaled_dot_product_attention` uses fused, memory-efficient kernels. The manual `softmax(QKᵀ/√d)V` path is kept for readability and is tested to give the same output. |
| **Dropout 0** | All training runs see < 1 epoch, so no token is repeated and there's nothing to overfit. Dropout would only slow learning. |
| **Bias terms kept** | Matches GPT-2 and costs only ~0.25% of parameters. |
| **KV cache, preallocated** | Without a cache each new token re-processes the whole context. Preallocated per-layer buffers avoid tensor concatenation on every step. When the context is full, the cache is rebuilt from the latest half-window (learned absolute positions can't slide). |

### Training

| Decision | Why |
|---|---|
| **fp16 autocast + GradScaler** (not bf16) | The T4 (Turing) has fp16 tensor cores but no bf16 support. Loss scaling stops small fp16 gradients from underflowing. Loss/softmax are computed in fp32. |
| **AdamW, decay only on 2-D weights** | Weight decay regularises matmul weights and embeddings. Decaying biases and LayerNorm gains brings no regularisation benefit and can hurt. |
| **β₂ = 0.95, LR 1e-3 → 1e-4, 500 warmup steps, cosine decay, grad clip 1.0** | Standard GPT-style settings. Small models tolerate a high LR, warmup protects the early Adam statistics, and clipping guards against occasional spikes. |
| **32,768 tokens / step** (64 seq × 2 accumulation × 256) | A batch size that works well at this scale and fits the T4 comfortably. Gradient accumulation decouples it from GPU memory. |
| **10,000 steps = 328M tokens** | ~0.6 epochs of TinyStories, so no data is repeated. Fits a 1-2 h T4 session and is somewhat above the Chinchilla-optimal ~20 tokens/parameter (~250M tokens for 12M parameters). |
| **Atomic checkpoints every 500 steps** with all RNG states | A disconnect costs at most a few minutes. Writing to a temp file + `os.replace` means a disconnect mid-save can't corrupt the last good checkpoint. Restoring the data sampler's RNG makes resume exact, not approximate. |
| **Fixed eval batches** | Every periodic evaluation uses the same validation windows (fresh fixed-seed generator), so the curve shows model progress, not sampling noise. |

### Evaluation

- **Bits per byte (BPB)** = `loss / ln 2 × tokens / bytes`. Per-token loss depends on the
  tokenizer (bigger vocabulary → fewer, harder tokens), BPB doesn't. That's what makes the
  vocabulary ablation meaningful.
- **Full validation pass** (non-overlapping 256-token windows over all ~22k validation stories)
  for the reported numbers, instead of a random-batch estimate.
- **Fixed prompts × 4 decoding settings** (greedy, T=0.7/top-k 50, T=1.0/top-p 0.9, T=1.0) to
  show the trade-off between repetition (greedy) and errors (pure sampling).
- **LLM-as-judge** (optional), following the TinyStories paper: the judge sees the prompt, a `***`
  marker and the completion, and grades grammar, coherence and creativity from 1-10 as structured
  JSON. It defaults to Claude Opus 5.5 with server-side refusal fallback enabled, and skips
  itself without an API key.

---

## Results

> ⏳ **Placeholders.** The tables below are filled automatically by `python -m utils.update_readme`
> once the notebook has been run and `results/` copied into the repo. Plots appear as soon as the
> PNG files exist.

### Main model

<!-- BEGIN:main_results -->
| Model | Params (total / non-emb.) | Train tokens | Train time (T4) | Throughput | Val loss | Val PPL | Val BPB |
|---|---|---|---|---|---|---|---|
| main (6L/6H/384d, V=4096) | 12.32M / 10.65M | 328M | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |
<!-- END:main_results -->

![Training curves](results/main/loss_curve.png)

### Sample generations

<!-- BEGIN:samples -->
⏳ Run `evaluate.py`; three samples will appear here. All 40 generations (10 prompts × 4 decoding
settings) are saved in `results/main/samples.md`.
<!-- END:samples -->

### LLM-as-judge scores (optional)

<!-- BEGIN:judge -->
⏳ Run `llm_judge.py` with an `ANTHROPIC_API_KEY` to fill this table (grammar / coherence /
creativity per decoding setting).
<!-- END:judge -->

### KV-cache speedup

<!-- BEGIN:kv_cache -->
⏳ Filled from `results/main/kv_cache_benchmark.json`. For reference, a CPU run of the main
architecture (random weights, 255 greedy tokens) measured **5.5× at batch 1 and 17× at batch 8**,
with identical outputs.
<!-- END:kv_cache -->

Without a cache, step *t* runs all *t* tokens through the network (O(T²) total work). With it,
each step runs one token and reads the stored keys/values (O(T)). The benchmark generates a full
context window greedily both ways and asserts the outputs are **identical**. The test suite checks
the same for every attention/position variant.

### Tokenizer vs Hugging Face `tokenizers`

<!-- BEGIN:tokenizer -->
⏳ Filled from `results/tokenizer_comparison.md` (`python -m bpe.compare_hf`): compression
(bytes/token), training time, encoding throughput and vocabulary overlap.
<!-- END:tokenizer -->

Expected picture: compression should be essentially identical (same algorithm, same
pre-tokenizer; only tie-breaking between equally frequent pairs differs). On a small synthetic
smoke test the two produced exactly the same token counts with 99.9% vocabulary overlap. Speed
is measured rather than assumed: the chunk cache makes the pure-Python encoder much faster on
repetitive text like TinyStories than its cold-cache speed suggests.

---

## Ablation study

Every run uses the baseline architecture/hyperparameters (`configs/ablations/base.yaml`) and
the **same budget of 65.5M training tokens** (2,000 steps × 32,768 tokens), changing one factor at
a time. The baseline is shared by all four groups and trained once.

| Group | Configs | Parameters |
|---|---|---|
| Model size | `size_3m` (5L/192d) · `size_12m` (6L/384d) · `size_30m` (8L/512d) | 3,060,288 · 12,318,720 · 27,448,320 |
| Vocabulary | `vocab_1024` · `vocab_4096` · `vocab_8192` | 11,139,072 · 12,318,720 · 13,891,584 |
| Positions | `pos_learned` · `pos_rope` | 12,318,720 · 12,220,416 |
| Weight tying | `tie_on` · `tie_off` | 12,318,720 · 13,891,584 |

<!-- BEGIN:ablations -->
| Group | Run | Params (M) | Tokens (M) | Val loss | Val PPL | Val BPB | Train time (min) | Throughput (k tok/s) |
|---|---|---|---|---|---|---|---|---|
| ⏳ | run `python run_ablations.py` | | | | | | | |
<!-- END:ablations -->

| | |
|---|---|
| ![Model size](results/ablations/model_size.png) | ![Vocabulary size](results/ablations/vocab_size.png) |
| ![Positional encoding](results/ablations/pos_encoding.png) | ![Weight tying](results/ablations/weight_tying.png) |

Each plot shows validation loss (nats/token, left) and validation bits per byte (right) against
tokens seen, on shared axes.

### Findings and interpretation

> ⏳ The *hypotheses* below are what the literature predicts. After running, replace each
> "Observed" line with what your plots show. The notebook's results section and
> `results/ablations/summary.md` have the numbers.

1. **Model size.** *Hypothesis:* at a fixed token budget, loss falls smoothly with size (Kaplan et
   al., 2020), with diminishing returns. The 30M model should win on loss, but costs ~2× the
   compute per token of the 12M model, so in wall-clock terms it may not.
   *Observed:* ⏳
2. **Vocabulary size.** *Hypothesis:* per-token loss *rises* with vocabulary size (each token
   carries more information), so only **BPB** is a fair comparison. Larger vocabularies also
   cover more text per token: 65.5M tokens at V=8192 is more stories than at V=1024. That favours
   large vocabularies at an equal token budget, while their embeddings are trained on fewer
   examples per row. Expect 4096-8192 to beat 1024 on BPB, with a small gap between 4096 and
   8192 on this simple-vocabulary dataset.
   *Observed:* ⏳
3. **Learned positions vs RoPE.** *Hypothesis:* RoPE converges slightly faster and reaches a
   slightly lower loss, since relative position is built into attention instead of being
   learned from scratch, and it saves the 98k position-embedding parameters. At context 256 the
   gap should be small.
   *Observed:* ⏳
4. **Weight tying.** *Hypothesis:* tying is roughly neutral to slightly better at this scale
   despite 1.57M fewer parameters. The shared matrix gets gradient from both ends, which helps
   rare tokens.
   *Observed:* ⏳

---

## Tests

```bash
python -m pytest
```

| Test file | What it checks |
|---|---|
| `test_tokenizer.py` | round trip on random Unicode (Latin, Greek, Cyrillic, CJK, Arabic, emoji) with and without `<\|endoftext\|>`; special-token modes; save/load equality; **incremental trainer ≡ brute-force BPE** |
| `test_model.py` | output shapes; **causality** (future tokens don't affect past logits) for all variants; **initial loss ≈ ln V**; **overfits a single batch**; **manual attention ≡ SDPA**; closed-form parameter count; weight tying; decay groups |
| `test_generation.py` | KV-cache logits ≡ full forward (incl. chunked prefill); **greedy output identical with and without cache**; generation past the context limit; EOS stopping; top-k/top-p support |
| `test_data_and_checkpoint.py` | targets are inputs shifted by one; full-split iteration; LR schedule; **checkpoint restores identical state**; **10 steps + resume + 10 steps ≡ 20 straight steps (bit-identical weights)**; finished runs are skipped |
| `test_config.py` | every config loads; inheritance + overrides; typos are rejected |

---

## Limitations and next steps

**Limitations**

- **One hyperparameter setting for all ablations.** The LR is not re-tuned per model size or
  vocabulary, so a size comparison partly reflects how well 1e-3 suits each size.
- **Single seed.** Each configuration is trained once, so small differences (around 0.01 nats)
  may be within seed-to-seed noise and should not be over-interpreted.
- **Short context (256 tokens).** Long stories are cut off, and the learned-position model can't
  generalise beyond 256 positions (RoPE could, with interpolation).
- **Dataset scope.** TinyStories is synthetic and deliberately simple. The model writes
  children's stories and nothing else, and it inherits GPT-3.5/4's stylistic habits.
- **Pure-Python tokenizer.** Training and cold-cache encoding are slower than a compiled
  implementation, and the cache relies on a small, repetitive vocabulary. Fine for this corpus,
  not for web-scale data.
- **Evaluation.** Perplexity and BPB measure fit, not story quality. The LLM judge is a noisy
  proxy for human judgement.

**Next steps**

- Modern architecture upgrades: RMSNorm, SwiGLU, grouped-query attention, no biases.
- Hyperparameter sweeps (LR × size) and multiple seeds with confidence intervals.
- Sliding-window KV cache with RoPE for unbounded generation, speculative decoding.
- Instruction-style fine-tuning on TinyStories-Instruct, or a small reward model.
- A Rust/C extension for BPE encoding, and training on TinyStoriesV2 (GPT-4-only stories).
- Interpretability: attention-pattern visualisation, probing the learned position embeddings.

---

## References

- R. Sennrich, B. Haddow, A. Birch. *Neural Machine Translation of Rare Words with Subword Units.* ACL 2016. [arXiv:1508.07909](https://arxiv.org/abs/1508.07909)
- A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever. *Language Models are Unsupervised Multitask Learners* (GPT-2). OpenAI, 2019.
- J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- R. Eldan, Y. Li. *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* 2023. [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)
- Also relevant: Press & Wolf, *Using the Output Embedding to Improve Language Models* (2017, weight tying); Xiong et al., *On Layer Normalization in the Transformer Architecture* (2020, pre-LN); Holtzman et al., *The Curious Case of Neural Text Degeneration* (2020, top-p); Kaplan et al., *Scaling Laws for Neural Language Models* (2020).

### Acknowledgements

Inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) (training-loop
structure, GPT-2 module naming, memmap data loading) and [minbpe](https://github.com/karpathy/minbpe)
(byte-level BPE design). All code here was written for this project.

## License

[MIT](LICENSE)
