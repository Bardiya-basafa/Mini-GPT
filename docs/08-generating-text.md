# 8 · Generating text

> **In one sentence:** to write, the model repeatedly turns its next-token scores into a choice
> (greedy, temperature, top-k or top-p) and appends it; a **KV cache** avoids recomputing the
> past at every step, making this several times faster.

[← Previous](07-training.md) · [Index](README.md) · [Next: Evaluation & experiments →](09-evaluation-and-experiments.md)

---

## 8.1 The generation loop

```mermaid
flowchart TD
    P["prompt: EOT token + 'Once upon a time'"] --> T["tokenize"]
    T --> M["model → scores for the next token"]
    M --> C["choose a token<br/>(decoding strategy)"]
    C --> A["append it"]
    A --> Q{"EOT token or<br/>length limit?"}
    Q -->|no| M
    Q -->|yes| D["decode ids → text"]
```

We always put `<|endoftext|>` in front of the prompt, because in training every story starts
right after that token. Generation stops when the model emits `<|endoftext|>` again ("the
end") or after `max_new_tokens` (default 200).

## 8.2 Decoding strategies: how to choose the next token

The model gives probabilities; *how* we pick from them changes the text a lot. Here are all the
strategies applied to the **same** next-token scores, using our real `sample_next_token`
function (20,000 draws each):

![Decoding strategies](images/sampling_strategies.png)

| Strategy | Rule | Effect on stories |
|---|---|---|
| **Greedy** | always take the most likely token | deterministic and safe, but small models get stuck in loops: *"...and they played and played and played..."* |
| **Temperature T** | divide scores by T before softmax | **T < 1** sharpens: safer, blander. **T > 1** flattens: more creative, more mistakes. T = 1 is the model's own distribution. |
| **Top-k** | keep only the k most likely tokens, renormalise, sample | cuts off the long tail of nonsense tokens |
| **Top-p (nucleus)** | keep the smallest set of tokens whose probabilities add up to ≥ p | adapts: few candidates when the model is sure, many when it isn't (Holtzman et al., 2020) |

These can be combined, e.g. temperature 0.7 + top-k 50 (one of the settings in our evaluation).

**Rules of thumb for this model:**
- best-looking stories: `--temperature 0.7 --top_k 50` or `--temperature 1.0 --top_p 0.9`
- reproducible output: `--greedy`, or any sampling setting with `--seed 42`

> 🔎 **In the code:** `sample_next_token()` and `generate()` in
> [`model/generate.py`](../model/generate.py); the command-line tool is
> [`sample.py`](../sample.py).

## 8.3 Why generation is slow without a cache

Without any tricks, to produce token number *t* we feed **all t tokens so far** through the
whole network, even though nothing about the earlier tokens has changed:

```text
step 1:  [<eot> Once upon a time]                → " there"
step 2:  [<eot> Once upon a time there]          → " was"      (recomputes everything)
step 3:  [<eot> Once upon a time there was]      → " a"        (recomputes everything again)
```

The work per step grows with the length, and the total work for a story grows with the **square**
of its length.

## 8.4 The KV cache

Look at attention again (chapter 5): a new token needs the **keys and values of all earlier
tokens**. Because of the causal mask, those keys and values never change once computed. A
token's past doesn't depend on its future. So we **store them** (the "KV cache") and, at each
step, push **only the newest token** through the network:

```mermaid
sequenceDiagram
    participant G as generate()
    participant M as Model
    participant C as KV cache
    G->>M: prefill: the whole prompt at once
    M->>C: store keys & values of every prompt token (every layer)
    M->>G: scores for the next token
    loop each new token
        G->>M: ONLY the new token
        M->>C: append its key & value
        C->>M: all stored keys & values
        M->>G: scores for the next token
    end
```

![Work with and without the KV cache](images/kv_cache_work.png)

**Measured speed-up** (main architecture, 255 greedy tokens, CPU): **5.5×** at batch size 1 and
**17×** at batch size 8. `evaluate.py` measures it on your GPU and writes
`kv_cache_benchmark.json`.

**Correctness check:** with greedy decoding, generation with and without the cache must produce
*exactly* the same tokens. The benchmark checks this, and `tests/test_generation.py` checks it
for every attention and position variant.

### What happens when the context is full?

The model can only see 256 tokens. Without a cache, we just keep the last 256 tokens (a sliding
window). With learned absolute positions, a cached key computed at "position 10" can't simply
become "position 9", so when the cache fills up we **rebuild it** from the most recent 128 tokens
and continue. Most TinyStories stories end well before that.

> 🔎 **In the code:** class `KVCache` in [`model/gpt.py`](../model/gpt.py) (preallocated
> buffers, so nothing is copied around every step); the cache logic inside
> `CausalSelfAttention.forward()`; `benchmark_kv_cache()` in
> [`model/generate.py`](../model/generate.py).

## 8.5 Try it

```bash
# a story from a prompt, three different samples
python sample.py --config configs/main.yaml --prompt "Once upon a time, there was a dragon who" \
       --temperature 0.8 --top_k 50 --num_samples 3 --seed 0

# let the model invent a story from nothing
python sample.py --config configs/main.yaml --top_p 0.9

# greedy, without the KV cache (slower, same result as with it)
python sample.py --config configs/main.yaml --prompt "Tom had a red ball." --greedy --no_kv_cache
```

| Option | Meaning | Default |
|---|---|---|
| `--prompt` | beginning of the story | empty (story from scratch) |
| `--num_samples` | how many different continuations | 1 |
| `--max_new_tokens` | length limit | 200 |
| `--temperature` | randomness | 0.8 |
| `--top_k`, `--top_p` | filtering | off |
| `--greedy` | always pick the most likely token | off |
| `--no_kv_cache` | disable the cache (for comparison) | off |
| `--seed` | make sampling reproducible | random |

---

## Check yourself

<details>
<summary>1. What happens to the probabilities when the temperature is below 1?</summary>

They get sharper: likely tokens become even more likely, so the output is safer but less varied.
</details>

<details>
<summary>2. How is top-p different from top-k?</summary>

Top-k always keeps a fixed number of tokens. Top-p keeps however many tokens are needed to reach
probability p: few when the model is confident, many when it's unsure.
</details>

<details>
<summary>3. Why does caching keys and values give exactly the same result as recomputing them?</summary>

Because of the causal mask, a token's key and value depend only on itself and earlier tokens, so
they never change when later tokens are added. Reusing them is exact, not an approximation.
</details>

---

[← Previous](07-training.md) · [Index](README.md) · [Next: Evaluation & experiments →](09-evaluation-and-experiments.md)
