# 3 · Tokenization: turning text into numbers

> **In one sentence:** the tokenizer chops text into frequently-occurring pieces ("tokens")
> and gives each piece an id number. Our tokenizer learns those pieces from the data with an
> algorithm called **Byte Pair Encoding (BPE)**.

[← Previous](02-neural-network-basics.md) · [Index](README.md) · [Next: Embeddings & positions →](04-embeddings-and-positions.md)

---

## 3.1 Why we need a tokenizer

A neural network only understands numbers (chapter 2). So we need a reversible translation:

```mermaid
flowchart LR
    A["'Once upon a time'"] -->|encode| B["[434, 438, 258, 442]"]
    B -->|decode| A
```

- **encode:** text → list of token ids (what the model reads)
- **decode:** token ids → text (turning the model's output back into words)

## 3.2 Three ways to chop text

| Approach | "unhappiness" becomes | Problem |
|---|---|---|
| **characters** | `u n h a p p i n e s s` (11 tokens) | sequences become very long, and the model must learn spelling from scratch |
| **whole words** | `unhappiness` (1 token) | needs a gigantic vocabulary; new or rare words ("Zorblax") can't be represented at all |
| **subwords** ✅ | `un` `happiness` or `un` `happ` `iness` | a good middle ground: common words are 1 token, rare words are built from pieces |

Modern language models use **subwords**, and BPE is the most popular way to learn them.

## 3.3 First, bytes

Computers store text as **bytes** (numbers from 0 to 255) using the **UTF-8** encoding. English
letters take 1 byte, other characters take 2-4:

| Character | UTF-8 bytes |
|---|---|
| `A` | `[65]` |
| `é` | `[195, 169]` |
| `你` | `[228, 189, 160]` |
| `🙂` | `[240, 159, 153, 130]` |

Our tokenizer starts from these **256 possible byte values** as its first 256 tokens. Any text in
any language, even emoji, can be written as bytes, so **every possible string can be encoded**
and nothing is ever "unknown". This is called a **byte-level** tokenizer (GPT-2 uses the same
idea).

## 3.4 Byte Pair Encoding, step by step

BPE was introduced for machine translation by Sennrich et al. (2016). The idea is very simple:

> **Repeat:** find the pair of neighbouring tokens that appears most often in the training text,
> and merge it into a new token.

Here are the **real first merges** our tokenizer learns on a small set of children's stories (from
`docs/make_figures.py`):

| New id | Merged pair | New token |
|---|---|---|
| 256 | `h` + `e` | `he` |
| 257 | `␣` + `t` | `␣t` |
| 258 | `␣` + `a` | `␣a` |
| 259 | `␣` + `s` | `␣s` |
| ... | ... | ... |
| 262 | `e` + `d` | `ed` |
| 263 | `␣t` + `he` | `␣the` ← built from two earlier merges! |

(`␣` stands for a space.) Notice how merges build on earlier merges: first `he`, then `␣t`,
then `␣t` + `he` = `␣the`. After enough merges, whole common words become single tokens.

Watch the same sentence get shorter as more merges are learned:

![BPE segmentation at different vocabulary sizes](images/bpe_segmentation.png)

- **0 merges:** 53 tokens, one per byte.
- **193 merges:** 13 tokens, every word is a single token.

```mermaid
flowchart TD
    S["Start: vocabulary = 256 bytes"] --> C["Count every neighbouring pair<br/>in the training text"]
    C --> M["Merge the most frequent pair<br/>into a NEW token (id 256, 257, ...)"]
    M --> Q{"Vocabulary big enough?"}
    Q -->|no| C
    Q -->|yes| D["Done: save the ordered list of merges"]
```

### Encoding new text

To encode text with a trained tokenizer, start from bytes and **replay the merges in the order
they were learned**: at each step apply the earliest-learned merge that's possible, until no
merge applies. Decoding is even easier: look up each id's bytes and join them.

## 3.5 Vocabulary size: a trade-off

The **vocabulary size** is the number of different tokens. Ours is **4096** = 256 bytes + 3839
merges + 1 special token.

![Compression vs vocabulary size](images/compression_vs_vocab.png)

| Bigger vocabulary | Smaller vocabulary |
|---|---|
| ✅ fewer tokens per story → the model sees more text in its 256-token window, and training covers more text | ✅ fewer embedding parameters |
| ❌ more parameters in the embedding table, and each token is seen less often during training | ❌ longer sequences, and the model must learn to assemble words from pieces |

TinyStories uses simple words, so 4096 tokens already cover almost every common word. The
**vocabulary ablation** (chapter 9) tests 1024, 4096 and 8192.

## 3.6 Pre-tokenization: don't merge across words

If we ran BPE on raw text, it might create silly tokens like `dog.` or `.␣The`, i.e. word +
punctuation combinations. So first we split the text into chunks with a **regular expression**
(a pattern-matching rule) borrowed from GPT-2, and merges **never cross chunk boundaries**:

```text
"Lily's dog ran fast!! It was 3 o'clock.   Wow"
  ↓ GPT-2 split pattern (real output)
['Lily', "'s", ' dog', ' ran', ' fast', '!!', ' It', ' was', ' 3', ' o', "'", 'clock', '.', '  ', ' Wow']
```

Rules it follows: letters stay together, numbers stay together, punctuation stays together,
common contractions (`'s`, `'ll`, `'ve`...) are separate, and **a word keeps the space in front of
it** (`' dog'`). That's why you see `␣` at the start of many tokens.

## 3.7 Special tokens

We add one extra token that isn't made of bytes: **`<|endoftext|>`** (id 4095). It marks the
boundary between stories:

```text
<|endoftext|> Once upon a time ... happy. <|endoftext|> Tom had a dog ... friends. <|endoftext|> ...
```

- During training, every story starts right after `<|endoftext|>`, so the model learns how
  stories begin and when they end.
- During generation, we start from `<|endoftext|>` (plus an optional prompt) and stop when the
  model produces `<|endoftext|>` again: "the story is finished".

## 3.8 Making it fast enough in pure Python

The full dataset is ~2 GB of text. Two tricks keep our hand-written tokenizer practical:

**Training (learning merges) on 64 MB of stories.** A naive BPE recounts every pair after every
merge. Ours:

1. counts each **unique chunk** once (`" happy"` might appear 500,000 times but is stored once with
   its count),
2. keeps an index "pair → which chunks contain it", so a merge only updates the chunks that
   actually contain the pair,
3. finds the most frequent pair with a **heap** (a data structure that gives you the maximum
   quickly) instead of scanning all pairs.

**Encoding (all 2 GB).** Children's stories reuse the same few thousand words, so we **cache**
the token ids of every chunk we've seen. After a short warm-up, almost every word is a dictionary
lookup. On top of that, the work is split across all CPU cores (**multiprocessing**).

> 🔎 **In the code:** [`bpe/tokenizer.py`](../bpe/tokenizer.py)
> - `ByteBPETokenizer.train()`: learning merges (steps 1-3 above)
> - `_bpe()`: applying merges to one chunk
> - `encode_ordinary()` / `encode()`: text → ids (with the cache, with/without special tokens)
> - `decode()`: ids → text
> - `save()` / `load()`: stores the ordered merge list as JSON
>
> [`bpe/compare_hf.py`](../bpe/compare_hf.py) compares it with Hugging Face's fast Rust
> tokenizer trained on the same data.

## 3.9 Try it yourself

```python
from bpe import ByteBPETokenizer

stories = ["Once upon a time, there was a little girl named Lily.",
           "Lily had a little dog. The dog was happy."] * 50
tok = ByteBPETokenizer()
tok.train(stories, vocab_size=300)         # 256 bytes + 43 merges + <|endoftext|>

ids = tok.encode("Lily had a happy dog.<|endoftext|>")
print(ids)                                  # a list of numbers
print([tok.token_str(i) for i in ids])      # see the pieces
print(tok.decode(ids))                      # back to the original text, exactly
```

---

## Check yourself

<details>
<summary>1. Why does our tokenizer start from 256 bytes instead of letters?</summary>

Every possible text (any language, emoji, symbols) can be written as UTF-8 bytes, so nothing is
ever "unknown" and decoding is always exact.
</details>

<details>
<summary>2. What does one BPE training step do?</summary>

It finds the most frequent pair of neighbouring tokens in the training text and merges it into a
new token.
</details>

<details>
<summary>3. Why do we split text with a regex before running BPE?</summary>

So merges never cross word/punctuation boundaries. Otherwise the vocabulary fills up with
combinations like "dog." and "dog," instead of reusable pieces.
</details>

<details>
<summary>4. What is <code>&lt;|endoftext|&gt;</code> used for?</summary>

It separates stories in the training data and acts as the start/stop signal during generation.
</details>

---

[← Previous](02-neural-network-basics.md) · [Index](README.md) · [Next: Embeddings & positions →](04-embeddings-and-positions.md)
