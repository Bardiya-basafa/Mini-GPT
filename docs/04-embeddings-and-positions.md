# 4 · Embeddings & positions

> **In one sentence:** each token id is replaced by a learned vector of 384 numbers (its
> **embedding**), and information about *where* the token sits in the sentence is added, either
> as another learned vector (**learned positions**) or by rotating vectors (**RoPE**).

[← Previous](03-tokenization.md) · [Index](README.md) · [Next: Attention →](05-attention.md)

---

## 4.1 Token ids are just names

A token id like `3` (say, `" cat"`) carries no meaning by itself. The number 3 isn't "closer" to
4 (`" dog"`) than to 4000. We need a representation where **similar tokens look similar**.

## 4.2 Embeddings: a lookup table of vectors

An **embedding table** is a matrix with **one row per token** (4096 rows) and **one column per
feature** (384 columns). To embed a token, we simply **look up its row**:

![Embedding lookup](images/embedding_lookup.png)

- At the start, the table is filled with small random numbers.
- During training, the rows are adjusted like any other parameters. Tokens used in similar ways
  (`" cat"`, `" dog"`) end up with similar vectors, because that helps predict what comes next.
- The 384 columns don't have human-readable meanings like "is an animal". The model invents
  whatever features help it.

For a batch, ids of shape `(B, T)` become vectors of shape `(B, T, 384)`.

> 🔎 **In the code:** `self.wte = nn.Embedding(vocab_size, n_embd)` in
> [`model/gpt.py`](../model/gpt.py). "wte" = **w**eights of **t**oken **e**mbedding (GPT-2's name).

## 4.3 Why position matters

Attention (next chapter) on its own treats its input like a **bag of words**: it has no idea of
order. But order changes meaning:

- *"The dog chased the cat."*
- *"The cat chased the dog."*

Same tokens, different story. So we must give the model the **position** of every token.

## 4.4 Option 1 (default): learned position embeddings

Exactly like token embeddings, but indexed by position: a second table with one row per
position (0 to 255). The vector for position `t` is **added** to the token's vector:

```mermaid
flowchart LR
    T["token ' cat'<br/>at position 5"] --> E1["token table row for ' cat'<br/>(384 numbers)"]
    T --> E2["position table row 5<br/>(384 numbers)"]
    E1 --> P(("+"))
    E2 --> P
    P --> O["input vector for the model<br/>(384 numbers)"]
```

- ✅ simple, and it's what GPT-2 does
- ❌ the model only knows positions 0-255, because there are only 256 rows. It can't handle longer
  texts.
- ❌ "position 5" and "position 6" are unrelated vectors at first, so the model must *learn*
  that they are neighbours

> 🔎 **In the code:** `self.wpe = nn.Embedding(block_size, n_embd)` (only when
> `pos_encoding: learned`), added in `GPT.forward()`.

## 4.5 Option 2: RoPE (Rotary Position Embedding)

RoPE (Su et al., 2021) is what most modern LLMs (LLaMA, Mistral, ...) use. Instead of adding a
position vector, it **rotates** the vectors used inside attention by an angle that depends on the
position.

Think of a clock hand: the same hand points in a different direction depending on the time. Each
pair of numbers in a vector is treated as a little 2-D arrow, and the arrow at position `p` is
rotated by `p × θ`:

![RoPE rotation](images/rope.png)

**Why rotation is clever:** attention compares two vectors with a dot product (chapter 5). If
word A is rotated by angle `a` and word B by angle `b`, their dot product only depends on the
**difference** `a − b`. So attention automatically "sees" **how far apart** two words are
(relative position), not their absolute positions. *"The cat"* means the same thing at the start
of a story or in the middle.

Different pairs of numbers rotate at **different speeds** (right panel): fast-rotating pairs
encode fine detail ("the previous word"), slow-rotating pairs encode coarse position ("about 50
tokens ago"). It's like the second, minute and hour hands of a clock.

| | Learned (default) | RoPE |
|---|---|---|
| How | add a learned vector per position | rotate queries & keys inside attention |
| Extra parameters | 256 × 384 = 98,304 | **0** (angles are fixed by a formula) |
| Encodes | absolute position | relative distance |
| Used by | GPT-2 | LLaMA, Mistral, most modern LLMs |

The **positional encoding ablation** (chapter 9) trains both and compares them.

> 🔎 **In the code:** `build_rope_cache()` precomputes the cos/sin tables, `apply_rope()` rotates
> queries and keys, and the attention layer calls it when `pos_encoding: rope`. All in
> [`model/gpt.py`](../model/gpt.py).

---

## Check yourself

<details>
<summary>1. What is an embedding table, and what are its dimensions in our main model?</summary>

A learned matrix with one vector per token. Ours is 4096 rows (vocabulary) × 384 columns (model
width).
</details>

<details>
<summary>2. Why can't the model work without positional information?</summary>

Attention compares tokens regardless of order. Without positions, "the dog chased the cat" and
"the cat chased the dog" would look identical.
</details>

<details>
<summary>3. What is the main advantage of RoPE over learned position embeddings?</summary>

Attention scores depend only on the relative distance between tokens, and it needs no extra
parameters. In principle it also isn't tied to a fixed table of positions (our implementation
still uses a 256-token window).
</details>

---

[← Previous](03-tokenization.md) · [Index](README.md) · [Next: Attention →](05-attention.md)
