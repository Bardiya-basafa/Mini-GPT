# 2 · Neural networks in plain words

> **In one sentence:** a neural network is a big math formula with millions of adjustable
> numbers; training means nudging those numbers, step by step, so the formula's answers get less
> wrong.

[← Previous](01-what-is-a-language-model.md) · [Index](README.md) · [Next: Tokenization →](03-tokenization.md)

---

## 2.1 Everything is numbers

Computers can't read. Before a neural network can do anything with text, the text must become
numbers (chapter 3 shows how). A few words for "collections of numbers":

| Name | What it is | Example | "Shape" |
|---|---|---|---|
| **scalar** | one number | `3.7` | `()` |
| **vector** | a list of numbers | `[0.2, -1.0, 0.5]` | `(3,)` |
| **matrix** | a table (rows × columns) | `[[1, 2], [3, 4], [5, 6]]` | `(3, 2)` |
| **tensor** | any number of dimensions (a vector of matrices, ...) | a batch of 64 sequences × 256 tokens × 384 numbers | `(64, 256, 384)` |

You'll see shapes written as letters in the code:

| Letter | Meaning | Typical value here |
|---|---|---|
| `B` | batch size: how many text snippets we process at once | 64 |
| `T` | time / sequence length: tokens per snippet | 256 |
| `C` or `d` | channels / model width: numbers used to describe each token | 384 |
| `V` | vocabulary size: number of different tokens | 4096 |

So `(B, T, C)` = "for each of B snippets, for each of T tokens, a vector of C numbers".

## 2.2 The basic building block: a linear layer

The simplest "layer" takes a vector in and gives a vector out by **multiplying by a matrix and
adding a vector**:

$$ y = W x + b $$

```text
        x (input)         W (weights, learned)        b (bias, learned)     y (output)
       [ 1.0 ]          [  0.5  -1.0   2.0 ]            [ 0.1 ]           [ 0.5·1 − 1·2 + 2·3 + 0.1 ] = [ 4.6 ]
       [ 2.0 ]    →     [  1.0   0.0  -0.5 ]     +      [ 0.0 ]     =     [ 1·1 + 0·2 − 0.5·3 + 0   ] = [−0.5 ]
       [ 3.0 ]
```

Each output number is a **weighted sum** of the input numbers. The weights `W` and bias `b` are
the **parameters**: the adjustable numbers the network learns. Our main model has
**12,318,720** of them.

> 🔎 **In the code:** `nn.Linear(in, out)` in PyTorch is exactly this. `model/gpt.py` uses it
> for attention (`c_attn`, `c_proj`) and the MLP (`c_fc`, `c_proj`).

## 2.3 Adding a "bend": activation functions

Stacking linear layers alone is pointless: two matrix multiplications in a row are equivalent to
a single one. So between layers we apply a simple **non-linear** function to every number, for
example ReLU (`max(0, x)`) or GELU, the smooth version we use:

![Activation functions](images/gelu.png)

With these bends, a stack of layers can approximate almost any relationship between input and
output. That's what makes a network **deep** and powerful.

```mermaid
flowchart LR
    X["input vector"] --> L1["Linear"] --> A1["GELU"] --> L2["Linear"] --> A2["GELU"] --> L3["Linear"] --> Y["output vector"]
```

## 2.4 How wrong is the network? The loss

To improve, the network needs a single number that says **how wrong** it is: the **loss**.
For a language model the loss is small when the model gave a **high probability to the correct
next token** and large when it didn't (chapter 7 has the exact formula, called cross-entropy).

Training = **make the loss as small as possible**.

## 2.5 Learning: gradient descent

Imagine standing on a hilly landscape in the fog, wanting to reach the lowest valley. You can't
see far, but you can feel which way the ground slopes under your feet. So you take a step
downhill, feel again, take another step... That's **gradient descent**:

- the landscape = the loss for every possible setting of the parameters
- the slope under your feet = the **gradient** (for every parameter: "if I increase you a bit,
  does the loss go up or down, and how fast?")
- the step size = the **learning rate**

$$ \text{new parameter} = \text{old parameter} - \text{learning rate} \times \text{gradient} $$

![Gradient descent with different learning rates](images/gradient_descent.png)

The learning rate matters a lot: too small and training takes forever; too large and you jump
over the valley and may never settle (or "explode"). Chapter 7 shows the **schedule** we use
to change the learning rate during training.

### Who computes the gradient? Backpropagation

With 12 million parameters, computing each gradient by hand is impossible. **Backpropagation**
does it automatically: after computing the loss (the **forward pass**), it walks backwards
through every operation and applies the chain rule from calculus (the **backward pass**). In
PyTorch it's one line: `loss.backward()`.

```mermaid
flowchart LR
    I["input"] -->|forward pass| N["network"] -->|forward| L["loss"]
    L -.->|"backward pass:<br/>gradients for every parameter"| N
    N -.->|"optimizer step:<br/>nudge parameters"| N
```

## 2.6 Batches, steps and epochs

- Computing the loss on **all** data before every step would be far too slow. Instead we use a
  small random **batch** (here 64 snippets of 256 tokens) per step. Its gradient is a noisy but
  good-enough estimate. This is **stochastic gradient descent**.
- One **step** = one parameter update.
- One **epoch** = having seen the whole dataset once. Our main run sees ~0.6 epochs (each story
  roughly once at most), which is plenty because TinyStories is big.

## 2.7 Training data vs validation data

We keep a separate pile of stories the model **never trains on**: the **validation set**. If
the model does well on training stories but badly on validation stories, it has
**memorised** instead of **learned** (**overfitting**). Here's how to read loss curves:

![How to read loss curves](images/curve_shapes.png)

## 2.8 Optimizers: smarter steps (Adam/AdamW)

Plain gradient descent uses the same step size for every parameter. **Adam** improves on this:

- **momentum:** it keeps a running average of recent gradients, like a ball rolling downhill
  that doesn't get stuck on small bumps;
- **adaptive step sizes:** parameters whose gradients are consistently large get smaller steps,
  rarely-updated ones get relatively larger steps.

**AdamW** adds **weight decay**: every step it shrinks the weights slightly towards zero. This
discourages extreme values and helps the model generalise. Chapter 7 explains which parameters
we decay and why.

## 2.9 Why a GPU?

A forward pass is mostly **matrix multiplications**: millions of independent
multiply-and-add operations. A CPU has a handful of fast cores; a **GPU** has thousands of
simpler cores that do these operations in parallel. Google Colab gives you a free **NVIDIA T4**
GPU, which trains our model in hours instead of weeks.

## 2.10 PyTorch in 15 lines

**PyTorch** is the Python library we use. It provides tensors (that can live on the GPU),
ready-made layers, automatic gradients and optimizers. This tiny example has every ingredient of
our training loop:

```python
import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))   # a tiny network
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

x = torch.randn(64, 3)            # a batch of 64 inputs, 3 numbers each
y = x.sum(dim=1, keepdim=True)    # the "correct answers" we want it to learn

for step in range(1000):
    prediction = model(x)                     # forward pass
    loss = ((prediction - y) ** 2).mean()     # how wrong? (one number)
    optimizer.zero_grad()                     # clear old gradients
    loss.backward()                           # backward pass: compute gradients
    optimizer.step()                          # nudge every parameter downhill
```

Our real training loop in `train.py` is this same loop with more features (mixed precision,
gradient accumulation, logging, checkpointing). Chapter 7 covers all of them.

---

## Check yourself

<details>
<summary>1. What are "parameters"?</summary>

The adjustable numbers inside the network (weights and biases) that training changes. Our main
model has 12,318,720 of them.
</details>

<details>
<summary>2. What does the learning rate control, and what happens if it is too large?</summary>

The size of each update step. If it's too large, the updates overshoot the minimum, so the loss
bounces around or explodes.
</details>

<details>
<summary>3. Why do we need a validation set?</summary>

To check that the model has learned patterns that generalise to new text, not just memorised the
training data (overfitting).
</details>

<details>
<summary>4. Why do we need activation functions like GELU between linear layers?</summary>

Without them, a stack of linear layers collapses into a single linear layer and can only learn
simple linear relationships.
</details>

---

[← Previous](01-what-is-a-language-model.md) · [Index](README.md) · [Next: Tokenization →](03-tokenization.md)
