# 5 · Attention: how words look at each other

> **In one sentence:** attention lets every token gather information from the earlier tokens
> that matter most to it, by comparing a "question" vector (query) with every other token's
> "label" vector (key) and taking a weighted average of their "content" vectors (values).

[← Previous](04-embeddings-and-positions.md) · [Index](README.md) · [Next: The Transformer / GPT →](06-transformer-and-gpt.md)

---

## 5.1 The problem attention solves

Read this: *"Lily found a puppy in the rain. **She** ..."*

To continue after **She**, the model must know that *She* = *Lily* (a girl), and that there's a
*puppy* and *rain* in the story. The information it needs is **spread over earlier words**, at
varying distances. Attention is the mechanism that lets the token *She* **look back and pick up
information** from *Lily*, *puppy* and *rain*.

## 5.2 Queries, keys and values: a search-engine analogy

Think of searching a video site:

| Search engine | Attention | Question it answers |
|---|---|---|
| what you type in the search box | **query (Q)** | "what am I looking for?" |
| each video's title/tags | **key (K)** | "what do I contain?" |
| the video itself | **value (V)** | "what information do I hand over if picked?" |

Every token produces **all three** vectors from its embedding, using three learned linear layers
(chapter 2). Then, for each token:

1. **Compare** its query with every token's key → a **score** per token (how relevant is it?).
2. **Normalise** the scores into weights that are positive and sum to 1 (**softmax**).
3. **Mix** the values using those weights → the token's new, context-aware vector.

```mermaid
flowchart LR
    X["token vectors"] --> Q["Linear → queries"]
    X --> K["Linear → keys"]
    X --> V["Linear → values"]
    Q --> S["scores = Q · Kᵀ / √d"]
    K --> S
    S --> M["causal mask:<br/>hide the future"]
    M --> SM["softmax → weights"]
    SM --> O["weighted sum of values"]
    V --> O
    O --> P["Linear (output projection)"]
```

## 5.3 A worked example with real numbers

Three tokens, tiny 2-number vectors. The token **"She"** is asking: *"who is the person here?"*

| Token | key (label) | value (content) |
|---|---|---|
| Lily | `[2.0, 0.0]` | `[1.0, 0.0]` |
| sat | `[0.0, 1.0]` | `[0.0, 1.0]` |
| She | `[0.5, 0.5]` | `[0.2, 0.2]` |

Query of "She" = `[1.5, 0.2]`.

**Step 1: scores (dot products).** Multiply matching entries and add:

```text
Lily: 1.5×2.0 + 0.2×0.0 = 3.00
sat:  1.5×0.0 + 0.2×1.0 = 0.20
She:  1.5×0.5 + 0.2×0.5 = 0.85
```

**Step 2: scale by 1/√d** (d = 2 here, so divide by 1.414): `[2.12, 0.14, 0.60]`. Without
scaling, big vectors give huge scores and the softmax becomes "all or nothing", which makes
training harder.

**Step 3: softmax.** Turn the scores into weights that sum to 1:

![Softmax](images/softmax.png)

```text
weights:  Lily 0.737   sat 0.102   She 0.161      (sum = 1)
```

**Step 4: weighted sum of values.**

```text
0.737 × [1.0, 0.0] + 0.102 × [0.0, 1.0] + 0.161 × [0.2, 0.2] = [0.769, 0.134]
```

The new vector for "She" is mostly made of Lily's content. **"She" has absorbed information
about Lily.** In the real model, vectors have 64 numbers per head and the query/key/value
layers are *learned*, so the model discovers by itself which questions to ask.

The whole computation in one formula (from the Transformer paper, Vaswani et al. 2017):

$$ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}} + \text{mask}\right) V $$

## 5.4 The causal mask: no peeking at the future

During training, the model reads a whole snippet at once and predicts the next token **at
every position** in parallel (chapter 7). If position 3 could look at position 4, it would just
copy the answer, which is cheating and useless at generation time, when the future doesn't exist
yet.

So each token may only attend to **itself and earlier tokens**. We enforce this by setting the
scores of future tokens to −∞ before the softmax, which makes their weights exactly 0:

![Causal mask](images/causal_mask.png)

The left picture is the real mask from our code: a lower-triangular matrix of "allowed" (✓)
cells. The right picture shows what attention weights look like after applying it: every row
sums to 1, and everything above the diagonal is 0.

That's what makes our model a **causal** (or "decoder-only") language model. A test in
`tests/test_model.py` checks it: changing future tokens never changes earlier outputs.

## 5.5 Multi-head attention: several questions at once

One attention pattern can only ask one kind of question. So we run **several attention
"heads" in parallel**, each with its own query/key/value layers, and each working on a slice of
the vector:

```mermaid
flowchart TD
    X["token vectors (384 numbers each)"] --> H1["head 1 (64 numbers)<br/>e.g. 'previous word?'"]
    X --> H2["head 2 (64 numbers)<br/>e.g. 'who is the subject?'"]
    X --> H3["head 3"]
    X --> H4["head 4"]
    X --> H5["head 5"]
    X --> H6["head 6 (64 numbers)<br/>e.g. 'what was the problem?'"]
    H1 --> C["concatenate: 6 × 64 = 384"]
    H2 --> C
    H3 --> C
    H4 --> C
    H5 --> C
    H6 --> C
    C --> P["output projection (Linear 384 → 384)"]
```

Our main model has **6 heads × 64 numbers = 384**. Heads specialise on their own during
training (the examples in the boxes are typical of what researchers find, not hard-coded).

## 5.6 Shapes, for when you read the code

| Step | Shape | Meaning |
|---|---|---|
| input `x` | `(B, T, 384)` | B snippets, T tokens, 384 numbers each |
| `c_attn(x)` then split | 3 × `(B, T, 384)` | queries, keys, values for all heads at once |
| reshape for heads | `(B, 6, T, 64)` | heads become an extra batch dimension |
| scores `q @ kᵀ` | `(B, 6, T, T)` | each token vs each token, per head |
| weights @ values | `(B, 6, T, 64)` | |
| merge heads | `(B, T, 384)` | |
| `c_proj` | `(B, T, 384)` | mixes information from the heads |

## 5.7 Two implementations of the same thing

| `attn_impl` | What it does | Why |
|---|---|---|
| `manual` | literally computes `softmax(QKᵀ/√d + mask) V`, storing the full T×T table | easy to read and to inspect |
| `sdpa` (default) | calls PyTorch's `F.scaled_dot_product_attention` | uses fused GPU kernels: faster, and it doesn't store the T×T table |

A test (`test_manual_attention_matches_sdpa`) checks that both give the same output.

> 🔎 **In the code:** class `CausalSelfAttention` in [`model/gpt.py`](../model/gpt.py).
> `c_attn` makes Q, K, V; `causal_mask` is the lower-triangular matrix; `c_proj` is the output
> projection. The KV-cache logic in the same function is explained in chapter 8.

---

## Check yourself

<details>
<summary>1. In one sentence each: what are the query, key and value?</summary>

Query: what this token is looking for. Key: what each token offers / is about. Value: the
information each token passes on if it gets attention.
</details>

<details>
<summary>2. Why do we divide the scores by √d?</summary>

To keep the scores at a reasonable size. Otherwise the softmax becomes extremely peaked
("all-or-nothing") and gradients get tiny.
</details>

<details>
<summary>3. What does the causal mask prevent, and why?</summary>

It stops tokens from attending to later (future) tokens. Otherwise the model could just copy the
next token during training, and it couldn't do that at generation time.
</details>

<details>
<summary>4. Why use several heads instead of one?</summary>

Each head can learn a different kind of relationship (previous word, subject of the sentence,
etc.) at the same time.
</details>

---

[← Previous](04-embeddings-and-positions.md) · [Index](README.md) · [Next: The Transformer / GPT →](06-transformer-and-gpt.md)
