# 9 · Evaluation & experiments

> **In one sentence:** we measure the model with numbers (validation loss, perplexity and
> **bits per byte**), by reading its stories (fixed prompts, optionally graded by an AI judge),
> and with **ablations**: controlled experiments that change one design choice at a time.

[← Previous](08-generating-text.md) · [Index](README.md) · [Next: Step-by-step Colab guide →](10-hands-on-colab-guide.md)

---

## 9.1 Three numbers, one idea

All three numbers measure **how surprised the model is by real stories it has never seen**
(the validation set). Lower is better for all of them.

| Number | Formula | Intuition |
|---|---|---|
| **Validation loss** | average −ln(p of the correct next token) | the training objective itself (chapter 7), in "nats per token" |
| **Perplexity (PPL)** | e^loss | "the model is as unsure as if it were choosing uniformly between PPL tokens" |
| **Bits per byte (BPB)** | loss ÷ ln 2 × tokens ÷ bytes | how many bits the model needs per byte of text; **comparable across tokenizers** |

![Perplexity vs loss](images/perplexity.png)

A perplexity of 4096 means "no idea at all" (a uniform guess over our 4096 tokens). A
perplexity of 3 means that, on average, the model hesitates between about 3 plausible tokens.

## 9.2 Why bits per byte? A worked example

Loss and perplexity are **per token**. But different tokenizers chop text into different numbers
of tokens, so per-token numbers can't be compared across tokenizers. Take the 53-byte sentence
from chapter 3 and imagine **two equally good models** (numbers chosen for illustration):

| | Tokenizer A (bytes only) | Tokenizer B (4096-token vocabulary) |
|---|---|---|
| tokens for the sentence | 53 | 13 |
| average loss per token | 1.00 nats | 4.08 nats |
| total surprise for the sentence | 53 × 1.00 = **53 nats** | 13 × 4.08 = **53 nats** |
| bits per byte | 53 ÷ ln 2 ÷ 53 = **1.44** | 53 ÷ ln 2 ÷ 53 = **1.44** |

Model B's per-token loss looks 4× worse, but it needs the same total "surprise" for the same
text: each of its tokens simply carries more text. **BPB divides by the amount of text instead
of the number of tokens**, so it's the fair way to compare the vocabulary sizes in the ablation.
(Each `<|endoftext|>` separator is counted as 1 byte, the same for every tokenizer.)

## 9.3 How `evaluate.py` measures them

Instead of a few random batches, it walks through the **entire validation split** (~22,000
stories) in back-to-back 256-token windows, so the numbers are exact and identical every time.
(The first tokens of each window have little context, which makes the numbers very slightly
pessimistic, but it's the same for every model.)

It also:

1. **plots the training curves** → `loss_curve.png`;
2. **generates stories** for **10 fixed prompts × 4 decoding settings** → `samples.md` / `samples.jsonl`;
3. **benchmarks the KV cache** (chapter 8) → `kv_cache_benchmark.json`;
4. writes everything to `metrics.json`.

The prompts live in [`configs/eval_prompts.yaml`](../configs/eval_prompts.yaml). Each one tests
something: keeping a character's name consistent, cause and effect, emotions, dialogue, solving
a problem:

```yaml
prompts:
  - "Once upon a time, there was a little girl named Lily. She loved to"
  - "Tom and his dog Max went to the park. Suddenly,"
  - "\"Can I have a cookie?\" asked Timmy. His mom said,"
  # ... 10 in total
decoding:
  greedy:          {greedy: true}
  temp0.7_topk50:  {temperature: 0.7, top_k: 50}
  temp1.0_topp0.9: {temperature: 1.0, top_p: 0.9}
  temp1.0_pure:    {temperature: 1.0}
```

**What to look for when reading the samples:** Is the grammar correct? Do characters keep their
names and genders? Does the story follow from the prompt? Does it end sensibly? Does greedy
decoding repeat itself more than sampling?

## 9.4 Optional: an AI judge

Numbers like perplexity don't tell you whether a story is *good*. The TinyStories paper had
GPT-4 grade stories like a teacher. [`llm_judge.py`](../llm_judge.py) does the same with Claude.
It shows the judge the prompt, a `***` marker and the model's continuation, and asks for scores
from 1 to 10:

| Criterion | Question |
|---|---|
| **grammar** | spelling, punctuation, correct sentences? |
| **coherence** | does it follow from the beginning, keep characters and facts consistent, make sense? |
| **creativity** | is the plot interesting and engaging for a child? |

The answers come back as structured JSON, and the script averages them per decoding setting →
`judge_summary.md`. It needs an `ANTHROPIC_API_KEY` (paid per use, one request per story, 40
stories). **Without a key it just prints a message and skips**, so it never breaks the notebook.

## 9.5 Ablations: one change at a time

An **ablation** is a controlled experiment: take a baseline, change **exactly one thing**, train
again with **the same budget**, and compare. It answers "does this design choice actually help?"

Our baseline is the main architecture trained on **65.5 million tokens** (2,000 steps; shorter
than the main run so all experiments fit on a free GPU). Every run gets exactly that many
training tokens.

```mermaid
flowchart TD
    B["Baseline<br/>12.3M params · vocab 4096 · learned positions · tied weights"]
    B --> S["Model size<br/>3M · 12M · 27M params"]
    B --> V["Vocabulary<br/>1024 · 4096 · 8192 tokens"]
    B --> P["Positions<br/>learned · RoPE"]
    B --> W["Weight tying<br/>tied · untied"]
```

| Group | Runs | What it tests |
|---|---|---|
| **Model size** | 5 layers × 192 wide (3.06M) · baseline (12.3M) · 8 layers × 512 wide (27.4M) | do bigger models learn more from the same data? |
| **Vocabulary** | 1024 · 4096 · 8192 tokens | short sequences vs. small embedding tables (compare with **BPB**!) |
| **Positional encoding** | learned · RoPE | absolute vs. relative position (chapter 4) |
| **Weight tying** | tied · untied (+1.57M params) | does sharing embedding and output matrices help? (chapter 6) |

The baseline appears in all four groups but is **trained only once**: 7 runs in total, about
1.5-2.5 hours on a T4, and each group can be run separately.

### What the literature predicts (check it against your results!)

1. **Size:** bigger is better at equal data, with diminishing returns. But the 27M model costs
   ~2× the compute per token.
2. **Vocabulary:** per-token loss *rises* with vocabulary size (each token carries more
   information), so only BPB is fair. Bigger vocabularies also cover more text with the same token
   budget.
3. **RoPE:** usually slightly better and converges faster, with zero position parameters.
4. **Tying:** neutral to slightly better at this scale despite fewer parameters.

### Reading the ablation plots

`run_ablations.py` draws one figure per group, each with two panels sharing the x-axis (training
tokens):

- **left:** validation loss in nats/token (fine for comparing runs with the same tokenizer)
- **right:** validation **bits per byte** (use this one for the vocabulary group)

Every line is labelled at its end with its final value. A gap that's consistent across the whole
curve is more convincing than one that only appears at the end. Every run is trained with one
random seed, so treat tiny differences (around 0.01) as possibly noise.

## 9.6 Where all the results go

| File | Made by | Contains |
|---|---|---|
| `results/tokenizer_comparison.md` | `python -m bpe.compare_hf` | our tokenizer vs. Hugging Face's |
| `results/main/metrics.json` | `evaluate.py` | loss, PPL, BPB, parameters, training time |
| `results/main/loss_curve.png` | `evaluate.py` | training curves |
| `results/main/samples.md` | `evaluate.py` | 40 generated stories |
| `results/main/kv_cache_benchmark.json` | `evaluate.py` | speed-up + identical-output check |
| `results/main/judge_summary.md` | `llm_judge.py` | AI-judge scores (optional) |
| `results/ablations/*.png`, `summary.md` | `run_ablations.py` | ablation plots and table |

Finally, `python -m utils.update_readme` copies the key numbers into the project's main
README.md, filling the places marked ⏳.

---

## Check yourself

<details>
<summary>1. A model has validation loss 1.1. What is its perplexity?</summary>

e^1.1 ≈ 3.0. On average it's about as unsure as choosing between 3 tokens.
</details>

<details>
<summary>2. Why can't we compare the vocab-1024 and vocab-8192 models by their loss?</summary>

Loss is per token, and the two tokenizers split the same text into very different numbers of
tokens. Bits per byte normalises by the amount of text and is comparable.
</details>

<details>
<summary>3. What makes an ablation a fair comparison?</summary>

Only one factor changes, and everything else (data, number of training tokens, hyperparameters,
evaluation) stays the same.
</details>

---

[← Previous](08-generating-text.md) · [Index](README.md) · [Next: Step-by-step Colab guide →](10-hands-on-colab-guide.md)
