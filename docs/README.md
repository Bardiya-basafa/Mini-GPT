# Mini-GPT Tutorial: Start Here 👋

This tutorial explains **everything** in this project, from "what is a language model?" to "how
do I run it and read the results?". You don't need any background in machine learning. If you
can read a little Python (or are willing to learn as you go), you can follow it.

> **How to read this tutorial**
> - Read the chapters **in order**. Each one builds on the previous one.
> - Every chapter starts with a **one-sentence summary** and ends with **"Check yourself"**
>   questions (click to reveal the answers).
> - Boxes marked **🔎 In the code** point to the exact file and function that implements the idea.
> - Pictures were generated from this project's own code by
>   [`make_figures.py`](make_figures.py), so they show what the code really does.

---

## The whole project in one picture

```mermaid
flowchart LR
    A["📚 TinyStories<br/>2 million short<br/>children's stories"] --> B["✂️ Tokenizer<br/>text → numbers"]
    B --> C["🧠 GPT model<br/>learns to predict<br/>the next number"]
    C --> D["🏋️ Training<br/>~2 hours on a<br/>free Colab GPU"]
    D --> E["✍️ Generation<br/>writes new stories"]
    D --> F["📏 Evaluation<br/>how good is it?"]
```

We teach a small computer program (a **neural network** with about 12 million adjustable numbers)
to write children's stories. It learns by reading millions of stories and repeatedly playing one
game: **"guess the next word"**. After enough practice, it can write new stories on its own.

---

## Learning path

```mermaid
flowchart TD
    subgraph P1["Part 1 · The ideas (no code needed)"]
        C1["1 · What is a language model?"] --> C2["2 · Neural networks in plain words"]
        C2 --> C3["3 · Tokenization: text → numbers"]
        C3 --> C4["4 · Embeddings & positions"]
        C4 --> C5["5 · Attention"]
        C5 --> C6["6 · The Transformer / GPT"]
        C6 --> C7["7 · Training"]
        C7 --> C8["8 · Generating text"]
        C8 --> C9["9 · Evaluation & experiments"]
    end
    subgraph P2["Part 2 · Hands-on"]
        C10["10 · Step-by-step Colab guide"] --> C11["11 · Code tour"]
        C11 --> C12["12 · Troubleshooting & FAQ"]
    end
    C9 --> C10
```

| # | Chapter | You will learn | Time |
|---|---|---|---|
| 1 | [What is a language model?](01-what-is-a-language-model.md) | next-word prediction, why TinyStories | 10 min |
| 2 | [Neural networks in plain words](02-neural-network-basics.md) | numbers, vectors, layers, loss, gradient descent | 25 min |
| 3 | [Tokenization](03-tokenization.md) | bytes, BPE, how our tokenizer works | 25 min |
| 4 | [Embeddings & positions](04-embeddings-and-positions.md) | turning tokens into vectors, learned positions vs RoPE | 15 min |
| 5 | [Attention](05-attention.md) | queries, keys, values, the causal mask, multi-head | 25 min |
| 6 | [The Transformer / GPT](06-transformer-and-gpt.md) | blocks, residuals, LayerNorm, MLP, parameter counting | 20 min |
| 7 | [Training](07-training.md) | data pipeline, loss, AdamW, LR schedule, fp16, checkpoints | 30 min |
| 8 | [Generating text](08-generating-text.md) | greedy, temperature, top-k, top-p, KV cache | 20 min |
| 9 | [Evaluation & experiments](09-evaluation-and-experiments.md) | perplexity, bits per byte, ablations, LLM judge | 20 min |
| 10 | [Step-by-step Colab guide](10-hands-on-colab-guide.md) | run everything yourself, click by click | 30 min + training |
| 11 | [Code tour](11-code-tour.md) | every file, how they connect, how to change things | 30 min |
| 12 | [Troubleshooting & FAQ](12-troubleshooting-and-faq.md) | fixes for common problems | as needed |
| – | [Glossary](glossary.md) | every technical word, in one place | reference |

**In a hurry?** Read chapter 1, then jump to [chapter 10](10-hands-on-colab-guide.md) and run the
project. Come back to chapters 2-9 when you want to understand what you ran.

**Want to go line by line?** This tutorial explains the *ideas*. The
[hands-on course](../course/README.md) walks through **every line of the code** in runnable
notebooks, with a separate mini-tutorial for each tool (Python, NumPy, PyTorch, git, Colab, ...).

---

## What you need

| Thing | Why | Cost |
|---|---|---|
| A Google account | for Google Colab (free GPU) and Google Drive (saving progress) | free |
| A GitHub account | to store the code so Colab can download it | free |
| A web browser | everything runs in the browser, nothing to install on your computer | free |
| *(optional)* An Anthropic API key | for the optional "AI judge" that grades stories | pay-per-use |

## Regenerating the figures

```bash
python docs/make_figures.py      # writes docs/images/*.png
```
