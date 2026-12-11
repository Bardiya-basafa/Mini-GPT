# 1 · What is a language model?

> **In one sentence:** a language model is a program that looks at some text and guesses what
> comes next; repeat the guess over and over and it writes text.

[← Index](README.md) · [Next: Neural networks →](02-neural-network-basics.md)

---

## 1.1 The "guess the next word" game

You already use a language model: the word suggestions above your phone keyboard. Type
*"See you"* and it suggests *"tomorrow"*, *"soon"*, *"later"*. It has learned, from lots of text,
which words tend to follow which.

A language model does exactly this, just much better. Given the beginning of a sentence, it
produces a **probability for every possible next word**:

```text
"Once upon a time, there was a little ___"

   girl   ████████████████████  41%
   boy    ███████████           22%
   dog    █████                 10%
   cat    ████                   8%
   ...    (thousands of other words share the remaining 19%)
```

## 1.2 From guessing one word to writing a story

To write, the model plays the game in a loop. This is called **autoregressive generation**
("auto" = self, "regressive" = feeding back):

```mermaid
flowchart LR
    A["Once upon a time"] -->|"model guesses"| B["there"]
    B -->|"add it, guess again"| C["was"]
    C --> D["a"]
    D --> E["little"]
    E --> F["girl"]
    F --> G["..."]
```

1. Start with some text (the **prompt**), e.g. *"Once upon a time"*.
2. The model gives probabilities for the next word.
3. Pick one word (for example the most likely one, or a random one weighted by the probabilities).
4. Glue it onto the text and go back to step 2.
5. Stop when the model says "the story is over" (a special end marker) or a length limit is reached.

That's all ChatGPT-style systems do at their core, just with far bigger models and more training.

## 1.3 How does it learn?

Nobody writes rules like "after *little* comes *girl*". Instead:

1. We collect lots of text (here: ~2 million children's stories).
2. We hide the next word, let the model guess, and measure **how wrong** the guess was.
3. We nudge the model's internal numbers a tiny bit so that next time the correct word gets a
   higher probability.
4. Repeat millions of times.

```mermaid
flowchart LR
    T["Text from a story"] --> M["Model guesses<br/>next word"]
    M --> L["Measure the error<br/>(the 'loss')"]
    L --> U["Adjust the model's<br/>numbers slightly"]
    U --> M
```

Nobody has to label anything: the text itself provides the answers (the "next word" is always
in the data). This is called **self-supervised learning**, and it's why language models can
learn from huge amounts of raw text.

> 💡 **Words vs tokens.** For simplicity this chapter says "words". Real models work with
> **tokens**: pieces of words such as `" happ"` + `"ily"`. Chapter 3 explains why.

## 1.4 What is "GPT"?

**GPT** stands for **Generative Pre-trained Transformer**:

| Part | Meaning |
|---|---|
| **Generative** | it generates (writes) text |
| **Pre-trained** | it first learns from lots of raw text by next-word prediction |
| **Transformer** | the type of neural network inside (chapters 4-6) |

OpenAI's GPT-2 (2019) made this design famous. Our model uses the same design at a much smaller
size:

| | GPT-2 (small) | GPT-3 | **Our Mini-GPT** |
|---|---|---|---|
| Adjustable numbers ("parameters") | 124 million | 175 billion | **12 million** |
| Trained on | 40 GB of web text | ~570 GB of text | **~2 GB of children's stories** |
| Hardware | many GPUs | thousands of GPUs | **one free Colab GPU, ~2 hours** |

## 1.5 Why TinyStories?

A tiny model trained on internet text produces gibberish: the internet is too varied (science,
code, news, many languages). In 2023, researchers at Microsoft (Eldan & Li) created
**TinyStories**: about 2 million short stories written by GPT-3.5/GPT-4 using only words a
3-4-year-old understands. The first story in the dataset begins:

> *One day, a little girl named Lily found a needle in her room. She knew it was difficult to
> play with it because it was sharp. Lily wanted to share the needle with her mom...*

Because the vocabulary and grammar are simple, even models with only a few million parameters
learn to write **grammatical, mostly coherent stories**. That makes it perfect for learning how
language models work on a free GPU.

## 1.6 What this project builds

Every piece below is written **from scratch** in this repository (no ready-made model is
downloaded):

```mermaid
flowchart TD
    A["Raw stories (text)"] --> B["Tokenizer (chapter 3)<br/>bpe/tokenizer.py"]
    B --> C["Token ids saved to disk (chapter 7)<br/>data/prepare.py"]
    C --> D["GPT model (chapters 4-6)<br/>model/gpt.py"]
    D --> E["Training loop (chapter 7)<br/>train.py"]
    E --> F["Saved model (checkpoint)"]
    F --> G["Story generation (chapter 8)<br/>sample.py"]
    F --> H["Evaluation & experiments (chapter 9)<br/>evaluate.py, run_ablations.py"]
```

---

## Check yourself

<details>
<summary>1. What does a language model output when you give it some text?</summary>

A probability for every possible next token, i.e. how likely each one is to come next.
</details>

<details>
<summary>2. How does a model write a whole story if it only predicts one token at a time?</summary>

It repeats: predict the next token, append it to the text, predict again (autoregressive
generation), until an end marker or length limit.
</details>

<details>
<summary>3. Why is TinyStories a good dataset for a small model?</summary>

Its stories use a very small, simple vocabulary and grammar, so a small model can actually learn
the patterns and produce coherent text, which it couldn't do on diverse internet text.
</details>

---

[← Index](README.md) · [Next: Neural networks →](02-neural-network-basics.md)
