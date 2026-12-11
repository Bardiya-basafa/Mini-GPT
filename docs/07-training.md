# 7 · Training: how the model learns

> **In one sentence:** we repeatedly show the model random 256-token snippets of stories,
> measure how badly it predicts each next token (cross-entropy loss), and update its 12 million
> parameters with AdamW, about 10,000 times, using a few tricks that make this fast, stable and
> safe on a free GPU.

[← Previous](06-transformer-and-gpt.md) · [Index](README.md) · [Next: Generating text →](08-generating-text.md)

---

## 7.1 The pipeline at a glance

```mermaid
flowchart TD
    subgraph PREP["Once: data/prepare.py"]
        A["Download TinyStories"] --> B["Train tokenizer on 64 MB"]
        B --> C["Encode all stories (all CPU cores)"]
        C --> D[("train.bin / val.bin<br/>+ meta.json, tokenizer.json")]
    end
    subgraph LOOP["10,000 times: train.py"]
        E["Sample a batch of random windows"] --> F["Forward pass → loss"]
        F --> G["Backward pass → gradients"]
        G --> H["Clip gradients, AdamW step"]
        H --> E
    end
    D --> E
    LOOP --> L["Every 20 steps: log<br/>Every 500 steps: evaluate + checkpoint"]
```

## 7.2 Preparing the data (`data/prepare.py`)

Run once (≈ 20-30 minutes on Colab the first time):

1. **Download** TinyStories with Hugging Face `datasets` (~2.1 million training stories, ~22,000
   validation stories).
2. **Train the tokenizer** on a random 64 MB sample of the *training* stories (chapter 3). The
   validation stories are never used for this, so the evaluation stays fair.
3. **Encode** every story as `[<|endoftext|>] + tokens`, split across all CPU cores.
4. **Write** all ids back-to-back into `train.bin` and `val.bin`, using **uint16** (2 bytes per
   id, enough for ids up to 65,535). This halves the file size compared with normal 4-byte
   integers.
5. **Write `meta.json` last** (vocabulary size, token and byte counts). If it exists, the
   dataset is complete; if the script crashed halfway, it doesn't exist and the next run starts
   over.
6. **Optional backup:** with `--backup_dir`, the finished files are copied to Google Drive. In a
   new Colab session the script restores them in ~1 minute instead of rebuilding.

## 7.3 Making batches: random windows

`train.bin` is one huge row of token ids. We don't load it into memory. We **memory-map** it
(`np.memmap`): the operating system reads only the small pieces we actually touch.

Each batch cuts **64 windows** of 257 tokens at **random positions**:

![Random windows from train.bin](images/memmap_windows.png)

Each window becomes an **input** `x` (the first 256 tokens) and a **target** `y` (the same tokens
shifted one step to the left):

![Input and target are shifted by one](images/xy_shift.png)

So **one window gives 256 training examples at once**: "after `<eot>` comes `Once`", "after
`<eot> Once` comes `␣upon`", and so on. The causal mask (chapter 5) makes sure each position only
uses earlier tokens.

> 🔎 **In the code:** `TokenDataset.get_batch()` in [`data/dataset.py`](../data/dataset.py).

## 7.4 Measuring wrongness: cross-entropy loss

For each position, the model outputs probabilities for all 4096 tokens. The loss only looks at
the probability **p** it gave to the **correct** next token:

$$ \text{loss} = -\ln(p) $$

![Cross-entropy](images/cross_entropy.png)

- 100% sure and right → loss 0.
- Gives the right token only 10% → loss 2.3.
- **At the very start**, predictions are almost uniform: p ≈ 1/4096, so loss ≈ ln(4096) =
  **8.32**. When you start training, the first evaluation should print about 8.3. If it prints
  something very different, something is wrong (there's a test for this).

The reported loss is the average over all positions in the batch.

## 7.5 One training step, in detail

```mermaid
sequenceDiagram
    participant D as Data (train.bin)
    participant M as Model
    participant S as GradScaler
    participant O as AdamW
    loop gradient accumulation (2 micro-batches)
        D->>M: batch x, y (64 × 256 tokens)
        M->>M: forward pass (fp16) → loss
        M->>S: loss ÷ 2, then × scale factor
        S->>M: backward pass → gradients add up
    end
    S->>S: un-scale gradients
    M->>M: clip gradient norm to 1.0
    S->>O: optimizer step (skipped if inf/NaN)
    O->>M: parameters updated
    O->>O: zero the gradients
```

The next sections explain each piece.

## 7.6 AdamW and weight decay

We use **AdamW** (chapter 2) with settings that are standard for GPT-style models:

| Setting | Value | Meaning |
|---|---|---|
| `beta1` | 0.9 | how much "momentum" (memory of past gradients) |
| `beta2` | 0.95 | memory of past gradient *sizes*; slightly lower than the default 0.999 so it reacts faster |
| `weight_decay` | 0.1 | each step shrinks weights a little towards 0 (regularisation) |

**Only 2-D weight matrices are decayed** (linear layers and embeddings). Biases and LayerNorm
parameters are 1-D: decaying them gives no regularisation benefit and can hurt, for example by
fighting the LayerNorm scale.

> 🔎 **In the code:** `GPT.configure_optimizer()` in [`model/gpt.py`](../model/gpt.py).

## 7.7 The learning-rate schedule: warmup + cosine decay

The learning rate isn't constant:

![Learning rate schedule](images/lr_schedule.png)

- **Warmup (first 500 steps):** grow linearly from 0 to 0.001. At the start, Adam's running
  statistics are unreliable and gradients are large and noisy. Big steps right away could wreck
  the random initial model.
- **Cosine decay:** slowly lower the rate along a cosine curve down to 0.0001. Big steps early
  make fast progress; small steps at the end let the model settle into a good minimum.

> 🔎 **In the code:** `get_lr()` in [`train.py`](../train.py) (this exact function drew the
> figure).

## 7.8 Gradient clipping

Occasionally a batch produces a huge gradient, and one giant step could undo hours of training.
**Clipping** measures the total size ("norm") of all gradients together; if it's above **1.0**,
everything is scaled down to size 1.0. The direction is kept, only the step length is capped.
The logged `gnorm` value is this norm before clipping.

## 7.9 Gradient accumulation: big batches on a small GPU

We want each update to be based on **128 snippets** (32,768 tokens): bigger batches give less
noisy gradients. Instead of processing 128 at once, we process **2 micro-batches of 64** and
**add up** their gradients before updating:

```mermaid
flowchart LR
    A["micro-batch 1<br/>64 × 256 tokens"] --> G["gradients add up<br/>in memory"]
    B["micro-batch 2<br/>64 × 256 tokens"] --> G
    G --> U["ONE optimizer step<br/>= as if batch was 128"]
```

Each micro-batch's loss is divided by 2 so the sum equals the average. The result is the same
update as a batch of 128, using the memory of a batch of 64.

| | Value |
|---|---|
| micro-batch size | 64 sequences |
| accumulation steps | 2 |
| context length | 256 tokens |
| **tokens per optimizer step** | 64 × 2 × 256 = **32,768** |
| steps | 10,000 |
| **total training tokens** | **≈ 328 million** (~0.6 passes over TinyStories) |

## 7.10 Mixed precision: fp16 + GradScaler

Normal numbers in PyTorch use 32 bits (**fp32**). The T4 GPU has special hardware (tensor cores)
that multiplies **16-bit** numbers (**fp16**) many times faster. **Autocast** runs the big matrix
multiplications in fp16 and keeps sensitive operations (softmax, LayerNorm, the loss) in fp32.

The catch: fp16 can't represent very small numbers. Tiny gradients silently become **0** and
learning stalls. The **GradScaler** fixes this by multiplying the loss by a big factor
(e.g. 65,536) before the backward pass, which pushes all gradients into fp16's range, and
dividing them back before the update:

![Why fp16 needs loss scaling](images/fp16_scaling.png)

If the scale is too big and something overflows to infinity, the scaler **skips that step** and
lowers the factor. It adjusts automatically.

> **Why not bf16?** Newer GPUs support **bfloat16**, which has fp32's range and needs no
> scaler. The T4 (an older "Turing" GPU) has no fast bf16, so fp16 + GradScaler is the right
> choice there. On a newer GPU you can set `dtype: bfloat16` in the config.

## 7.11 Optional speed-up: `torch.compile`

`torch.compile` analyses the model and fuses many small GPU operations into fewer, faster ones.
It costs about a minute of compilation at the start and then often runs 1.2-1.5× faster. It's off
by default for robustness; turn it on with `--compile`.

## 7.12 Watching progress: evaluation and logs

| Every... | What happens | Where |
|---|---|---|
| 20 steps | log train loss, learning rate, grad norm, tokens/second, GPU memory | `train_log.csv` + screen |
| 500 steps | evaluate on 40 batches of train and validation data | `eval_log.csv` + screen |
| 500 steps | save a checkpoint | `ckpt_latest.pt` |

Evaluation always uses **the same fixed batches**, so changes in the curve reflect the model, not
which random batches were picked. What the output looks like (*numbers are illustrative*):

```text
[train] parameters: 12,318,720 total (1,671,168 embedding, 10,647,552 non-embedding)
[eval] step      0 | train 8.3180 | val 8.3176 | ppl 4095.12        ← ≈ ln(4096), as expected
[train] step     20/10,000 | loss 7.9012 | lr 4.20e-05 | gnorm 1.84 | 95.3k tok/s | mem 3120MB
...
[eval] step    500 | train 2.4511 | val 2.4609 | ppl 11.72
[ckpt] saved step 500 -> /content/drive/MyDrive/mini-gpt/runs/main/ckpt_latest.pt
```

How to read it: `loss` should fall fast at first and then slowly. `val` should stay close to
`train` (see "How to read a loss curve" in [chapter 2](02-neural-network-basics.md#27-training-data-vs-validation-data)).
`tok/s` tells you the speed. Optionally, `--wandb` also sends everything to
[Weights & Biases](https://wandb.ai) for live online charts.

## 7.13 Surviving disconnects: checkpoints and exact resume

Free Colab sessions can stop at any moment. Every 500 steps we save **everything** needed to
continue *exactly* where we left off:

| Saved | Why |
|---|---|
| model weights | obviously |
| optimizer state (Adam's momentum etc.) | otherwise the optimizer would "forget" and stumble |
| GradScaler state | its current scale factor |
| step, tokens seen, training time, best val loss | bookkeeping and the LR schedule |
| **all random number generators** (Python, NumPy, PyTorch CPU & GPU, data sampler) | so the resumed run draws **the same batches** it would have drawn |
| the full config | so we can rebuild the model later without the YAML file |

```mermaid
sequenceDiagram
    participant T as train.py
    participant D as Google Drive
    T->>D: step 500: save ckpt (write temp file, then rename)
    T->>D: step 1000: save ckpt
    Note over T: 💥 Colab disconnects at step 1,234
    Note over T: you re-run the same command
    T->>D: ckpt_latest.pt exists? → load it
    T->>T: continue from step 1000, same RNG state
```

Two details make this robust:

- **Atomic saves:** the checkpoint is written to a temporary file and then renamed. A disconnect
  during saving can't corrupt the previous checkpoint.
- **Log cleanup:** log rows written after the last checkpoint (steps 1001-1234 above) are removed
  on resume, so the curves have no duplicates.

A test (`test_resumed_training_equals_uninterrupted`) proves it: training 20 steps straight and
training 10 steps + "crash" + resume 10 steps give **bit-for-bit identical** weights.

> 🔎 **In the code:** class `Trainer` in [`train.py`](../train.py): `train_step()` (§7.5-7.10),
> `estimate_loss()` (§7.12), `state_dict()` / `load_checkpoint()` (§7.13). Atomic saving is in
> [`utils/checkpoint.py`](../utils/checkpoint.py), CSV logging in
> [`utils/logging_utils.py`](../utils/logging_utils.py).

---

## Check yourself

<details>
<summary>1. What loss should you see at step 0, and why?</summary>

About ln(4096) ≈ 8.32, because the freshly initialised model spreads its probability almost
evenly over all 4096 tokens.
</details>

<details>
<summary>2. How are the input x and target y related?</summary>

y is x shifted one position to the left: the target at each position is the next token.
</details>

<details>
<summary>3. What problem does the GradScaler solve?</summary>

Small gradients underflow to zero in fp16. Scaling the loss up before the backward pass keeps
them representable; they're scaled back down before the update.
</details>

<details>
<summary>4. Why do we save the random number generator states in checkpoints?</summary>

So a resumed run sees exactly the same batches (and dropout masks) as an uninterrupted run, which
makes resuming exact rather than approximate.
</details>

<details>
<summary>5. How many tokens does the model see per optimizer step, and in total?</summary>

64 × 2 × 256 = 32,768 per step, and 32,768 × 10,000 ≈ 328 million in total.
</details>

---

[← Previous](06-transformer-and-gpt.md) · [Index](README.md) · [Next: Generating text →](08-generating-text.md)
