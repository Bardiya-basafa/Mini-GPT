# 6 · The Transformer block and the whole GPT

> **In one sentence:** GPT is a stack of identical **blocks**; each block lets tokens exchange
> information (attention) and then lets each token "think" on its own (MLP), with
> **LayerNorm** keeping numbers well-behaved and **residual connections** carrying information
> straight through.

[← Previous](05-attention.md) · [Index](README.md) · [Next: Training →](07-training.md)

---

## 6.1 The big picture

```mermaid
flowchart TD
    I["token ids (B, T)"] --> E["token embedding<br/>(+ position embedding)"]
    E --> B1["Block 1"]
    B1 --> B2["Block 2"]
    B2 --> B3["..."]
    B3 --> B6["Block 6"]
    B6 --> LN["final LayerNorm"]
    LN --> H["LM head (Linear 384 → 4096)"]
    H --> O["logits: one score per vocabulary token,<br/>at every position (B, T, 4096)"]
```

We've already met the embeddings (chapter 4) and attention (chapter 5). This chapter covers
what's inside a block and what happens at the end.

## 6.2 Inside one block

```mermaid
flowchart TD
    X["x (B, T, 384)"] --> LN1["LayerNorm"]
    LN1 --> ATT["Causal multi-head attention<br/>(tokens talk to each other)"]
    ATT --> ADD1(("+"))
    X --> ADD1
    ADD1 --> LN2["LayerNorm"]
    LN2 --> MLP["MLP<br/>(each token thinks alone)"]
    MLP --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> Y["output (B, T, 384)"]
```

In code, the whole block is two lines:

```python
x = x + self.attn(self.ln_1(x))   # communicate
x = x + self.mlp(self.ln_2(x))    # compute
```

A nice way to remember it: **attention = communication** between tokens, **MLP = computation**
inside each token.

### The MLP (feed-forward network)

A small two-layer network applied to **each token separately**:

```text
384 numbers → Linear → 1536 numbers → GELU → Linear → 384 numbers
```

The middle layer is **4× wider** (1536), which gives room for lots of features ("this is a
character's name", "we're inside a quote", ...). The GELU "bend" makes it non-linear
(chapter 2):

![GELU vs ReLU](images/gelu.png)

### Residual connections (the "+" arrows)

Instead of *replacing* `x` with the sub-layer's output, each sub-layer **adds** its result to
`x`. Picture a **conveyor belt** (the "residual stream") running through the whole network.
Each block reads from the belt and adds a small modification back onto it.

Why it matters:
- information from the embeddings can flow straight to the end;
- during training, gradients can flow straight back to the early layers, so deep networks don't
  get stuck. This was the key idea of ResNets (2015) and is used by every Transformer.

### LayerNorm

**Layer normalisation** rescales each token's vector to have mean 0 and standard deviation 1
(then applies a learned scale and shift). It keeps the numbers in a healthy range no matter how
many blocks are stacked.

**Pre-LN vs post-LN:** the original Transformer put LayerNorm *after* each residual addition. GPT-2
moved it *before* each sub-layer ("pre-LN"), which keeps the residual stream a clean, unmodified
path and makes training much more stable. We use pre-LN.

## 6.3 The end of the network

1. **Final LayerNorm**: one last normalisation.
2. **LM head**: a linear layer from 384 numbers to **4096 scores** (one per vocabulary token).
   These raw scores are called **logits**. Softmax turns them into probabilities for the next
   token.

The model produces logits at **every position**: position *t*'s logits predict token *t+1*.
That's why one forward pass gives 256 predictions per snippet (chapter 7).

### Weight tying

The token embedding is a 4096 × 384 table ("token → vector"). The LM head is a 384 → 4096 layer
("vector → token scores"). Its weight matrix has the same shape, so we **reuse the embedding
table as the LM head**:

- tokens that are similar in meaning should be similar both as inputs and as outputs, so sharing
  the matrix makes sense;
- it saves 1,572,864 parameters (~13% of the model);
- the shared matrix gets training signal from both ends, which especially helps rare tokens.

The **weight-tying ablation** (chapter 9) checks whether it helps.

## 6.4 Initialisation: starting from sensible random numbers

Before training, all weights are random. *How* random matters:

- All weights start from a normal distribution with standard deviation **0.02** (as in GPT-2).
- The two layers that **write into the residual stream** (attention output and MLP output) are
  scaled down further by `1/√(2 × number of layers)`. Each of the 12 sub-layers adds to the belt.
  Without the scaling, the belt's values would grow with depth.

Result: at the start, the model predicts **almost uniform** probabilities over all 4096 tokens,
which gives a loss of ln(4096) ≈ **8.32** (chapter 7). A test checks this.

## 6.5 Counting the parameters

Our main model: 6 layers, 6 heads, width d = 384, context 256, vocabulary 4096.

| Part | Formula | Count |
|---|---|---|
| token embedding (shared with LM head) | V × d = 4096 × 384 | 1,572,864 |
| position embedding | T × d = 256 × 384 | 98,304 |
| attention, per layer | Q,K,V: 3d² + 3d; output: d² + d | 591,360 |
| MLP, per layer | d→4d: 4d² + 4d; 4d→d: 4d² + d | 1,181,568 |
| 2 LayerNorms per layer | 4d | 1,536 |
| final LayerNorm | 2d | 768 |
| **total** | 6 × (12d² + 13d) + V·d + T·d + 2d | **12,318,720** |

![Where the parameters live](images/param_breakdown.png)

More than half the parameters are in the MLPs. The training script prints this exact count at
the start of every run, and a test checks the formula.

## 6.6 Configuration: changing the architecture without touching code

Every number above comes from [`configs/main.yaml`](../configs/main.yaml):

```yaml
model:
  block_size: 256        # context length (tokens the model can see)
  n_layer: 6             # number of blocks
  n_head: 6              # attention heads per block
  n_embd: 384            # width d of every vector
  mlp_ratio: 4           # MLP hidden width = 4 × 384
  dropout: 0.0
  bias: true
  pos_encoding: learned  # or: rope
  tie_weights: true
  attn_impl: sdpa        # or: manual
```

Want a bigger model? Copy the file, change `n_layer` / `n_embd`, and train with the new config.
The ablation configs in [`configs/ablations/`](../configs/ablations/) do exactly this.

> 🔎 **In the code:** [`model/gpt.py`](../model/gpt.py): `MLP`, `Block`, and `GPT`
> (`__init__` builds everything, `_init_weights` is §6.4, `num_params` is §6.5, `forward` runs
> the network). The config dataclass is in [`model/config.py`](../model/config.py).

---

## Check yourself

<details>
<summary>1. What's the difference between what attention does and what the MLP does?</summary>

Attention moves information *between* tokens (communication); the MLP processes each token's
vector *on its own* (computation).
</details>

<details>
<summary>2. Why are residual connections important?</summary>

They give information and gradients a direct path through the network, so deep stacks of
blocks can be trained.
</details>

<details>
<summary>3. What are logits?</summary>

The raw scores (one per vocabulary token) produced by the LM head. Softmax turns them into
next-token probabilities.
</details>

<details>
<summary>4. What does weight tying share, and how many parameters does it save here?</summary>

The token-embedding matrix is reused as the LM head's weights, saving 4096 × 384 = 1,572,864
parameters.
</details>

---

[← Previous](05-attention.md) · [Index](README.md) · [Next: Training →](07-training.md)
