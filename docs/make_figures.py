"""Generate every figure used in the tutorial (docs/images/*.png).

Where possible the figures come from the project's *own* code: the real BPE
tokenizer, the real learning-rate schedule, the real sampling function, the
real RoPE tables, causal mask and parameter counts. That way the pictures
can't drift away from the implementation.

Run from the repository root:

    python docs/make_figures.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bpe import ByteBPETokenizer  # noqa: E402
from model.config import GPTConfig  # noqa: E402
from model.generate import sample_next_token  # noqa: E402
from model.gpt import GPT, build_rope_cache  # noqa: E402
from train import get_lr  # noqa: E402
from utils.config import load_config  # noqa: E402

OUT = ROOT / "docs" / "images"

# Palette (validated for colour-vision deficiencies; same as utils/plotting.py)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LIGHT_BLUE, LIGHT_ORANGE, LIGHT_GRAY = "#d5e5f9", "#fbdccf", "#ecebe6"
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, "#f0efec", ORANGE])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#eef4fc", BLUE, "#0d3d78"])

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "figure.facecolor": SURFACE})

# A small hand-written corpus of TinyStories-like text, used to train toy
# tokenizers for the tokenization figures (the real one is trained on 64 MB).
STORIES = [
    "Once upon a time, there was a little girl named Lily. She loved to play in the park with her red ball. "
    "One day, the ball rolled under a big tree. Lily was sad. Her friend Tom came and helped her get the ball. "
    "Lily said, \"Thank you, Tom!\" They played together all day and they were very happy.",
    "Tom had a little dog named Max. Max liked to run and jump. One day, Max saw a cat in the garden. "
    "The cat was small and scared. Tom said, \"Be nice, Max!\" Max stopped and wagged his tail. "
    "The cat was not scared anymore. Now Max and the cat are good friends.",
    "Once upon a time, there was a big bear who lived in the forest. The bear was hungry. He looked for food "
    "all day. He found a tree with lots of honey. The bees were angry, so the bear said sorry. "
    "The bees gave him a little honey, and the bear was happy.",
    "Sue wanted to bake a cake for her mom. She got flour, eggs and milk. She mixed them in a big bowl. "
    "Her dad helped her put the cake in the oven. When the cake was ready, it smelled very good. "
    "Her mom smiled and gave Sue a big hug. It was the best cake ever.",
    "One day, a little bird could not fly. It sat on the ground and cried. A kind girl named Mia saw the bird. "
    "She gave it some water and seeds. The next day, the bird felt better. It flew up to the sky and sang "
    "a happy song for Mia.",
    "Ben liked to play with his toy car. He made it go fast on the floor. One day, the car broke. "
    "Ben was very sad. His grandpa said, \"Let me help you.\" Grandpa fixed the car with some glue. "
    "Ben was happy again. He said, \"Thank you, Grandpa!\"",
    "There was a little fish who lived in a big blue sea. The fish wanted to see the world. "
    "He swam far away from home. He saw a big whale and many shells. Then he missed his mom, "
    "so he swam back home. His mom was happy to see him.",
    "Lily and Ben went to the beach. They built a big sandcastle. Then a wave came and the castle fell down. "
    "Lily was sad, but Ben said, \"Let's build a new one!\" They built an even bigger castle. "
    "They laughed and played until the sun went down.",
    "Once upon a time, there was a small cat named Kitty. Kitty liked to sleep in the sun. One day, "
    "it started to rain. Kitty ran inside and hid under the bed. When the rain stopped, she saw a rainbow. "
    "Kitty was happy and went back outside to play.",
    "Anna had a big red balloon. She held it very tight. But the wind was strong and the balloon flew away. "
    "Anna cried. Her brother saw the balloon in a tree. He climbed up and got it for her. "
    "Anna said, \"You are the best brother!\"",
    "A little boy named Jack found a shiny stone in the garden. He showed it to his mom. "
    "\"It is very pretty,\" said Mom. Jack put the stone in a box. Every day he looked at it and smiled. "
    "It was his special treasure.",
    "The sun was hot and the flowers were thirsty. A little girl named Rose got a can of water. "
    "She gave water to all the flowers. The next day, the flowers were big and bright. "
    "Rose was proud. She liked to help the flowers grow.",
]
HELD_OUT = [
    "Once upon a time, there was a little dog named Spot. Spot loved to play with his ball in the park. "
    "One day, he saw a big cat. The cat wanted to play too. They played together and became best friends.",
    "Mia had a new doll. She took it to the park. A boy named Sam asked to see it. Mia was kind and let him "
    "hold it. Sam smiled and said, \"Thank you!\" They played with the doll all day.",
]
SENTENCE = "Once upon a time, there was a little girl named Lily."


# ---------------------------------------------------------------------- #
# helpers
# ---------------------------------------------------------------------- #
def style(ax, xlabel="", ylabel="", title=None, grid=True):
    ax.set_facecolor(SURFACE)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    if title:
        ax.set_title(title, color=INK, loc="left")


def blank(ax):
    ax.set_axis_off()
    ax.set_facecolor(SURFACE)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote docs/images/{name}")


def label_end(ax, x, y, text, dx=6, dy=0):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", fontsize=9, color=INK_2)


def show_token(s: str) -> str:
    return s.replace(" ", "␣").replace("\n", "↵")


def toy_tokenizer(vocab_size: int) -> ByteBPETokenizer:
    tok = ByteBPETokenizer()
    tok.train(STORIES, vocab_size=vocab_size)
    return tok


# ---------------------------------------------------------------------- #
# Chapter 2: neural-network basics
# ---------------------------------------------------------------------- #
def fig_gradient_descent():
    f = lambda w: 0.5 * (w - 3) ** 2 + 1  # noqa: E731
    grad = lambda w: (w - 3)  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    ws = np.linspace(-1.5, 7.5, 200)
    for ax, (lr, title) in zip(axes, [(0.15, "learning rate too small: slow"),
                                      (0.7, "good learning rate: fast"),
                                      (1.9, "learning rate too large: overshoots")]):
        ax.plot(ws, f(ws), color=AXIS, linewidth=2)
        w = -1.0
        path = [w]
        for _ in range(8):
            w = w - lr * grad(w)
            path.append(w)
        path = np.array(path)
        ax.plot(path, f(path), color=ORANGE, linewidth=1.2, marker="o", markersize=6, zorder=3)
        ax.annotate("start", (path[0], f(path[0])), xytext=(8, 0), textcoords="offset points", color=INK_2, fontsize=9)
        ax.scatter([3], [1], marker="*", s=160, color=AQUA, zorder=4)
        ax.annotate("lowest loss", (3, 1), xytext=(0, -16), textcoords="offset points", ha="center",
                    color=INK_2, fontsize=9)
        ax.set_ylim(0, 15)
        style(ax, "weight w", "loss", title)
    fig.suptitle("Gradient descent: walk downhill on the loss, step size = learning rate",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "gradient_descent.png")


def fig_curve_shapes():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 120)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)

    train = 1.3 + 7 * np.exp(-12 * x) + rng.normal(0, 0.05, x.size)
    val = 1.35 + 7 * np.exp(-12 * x)
    axes[0].plot(x, train, color=BLUE, label="train")
    axes[0].plot(x, val, color=ORANGE, label="validation", linewidth=2)
    style(axes[0], "training progress", "loss", "healthy: both go down together")

    spiky = 1.6 + 7 * np.exp(-14 * x) + rng.normal(0, 0.15, x.size)
    spiky[70:] += np.linspace(0, 6, 50) ** 1.5 / 3 + rng.normal(0, 0.6, 50)
    axes[1].plot(x, spiky, color=BLUE, label="train")
    style(axes[1], "training progress", "", "unstable: learning rate too high")

    tr = 0.4 + 7 * np.exp(-10 * x) + rng.normal(0, 0.04, x.size)
    va = 1.6 + 6 * np.exp(-12 * x) + np.clip(x - 0.35, 0, None) * 2.5
    axes[2].plot(x, tr, color=BLUE, label="train")
    axes[2].plot(x, va, color=ORANGE, label="validation", linewidth=2)
    axes[2].annotate("validation goes back up:\nthe model memorises", (0.85, va[102]), xytext=(-150, 25),
                     textcoords="offset points", color=INK_2, fontsize=9, arrowprops=dict(arrowstyle="->", color=MUTED))
    style(axes[2], "training progress", "", "overfitting: train keeps falling, val rises")
    for ax in axes:
        ax.set_ylim(0, 9)
        ax.legend(frameon=False, labelcolor=INK_2, loc="upper right")
    fig.suptitle("How to read a loss curve (synthetic illustration, not real results)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "curve_shapes.png")


# ---------------------------------------------------------------------- #
# Chapter 3: tokenization
# ---------------------------------------------------------------------- #
def fig_bpe_segmentation():
    sizes = [257, 280, 330, 450]
    fig, axes = plt.subplots(len(sizes), 1, figsize=(13, 1.25 * len(sizes) + 0.6))
    max_x = 0.0
    for ax, v in zip(axes, sizes):
        tok = toy_tokenizer(v)
        ids = tok.encode(SENTENCE)
        x = 0.0
        for i, t in enumerate(ids):
            s = show_token(tok.token_str(t))
            w = max(len(s), 1) * 0.62 + 0.25
            ax.add_patch(FancyBboxPatch((x, 0.1), w - 0.12, 0.8, boxstyle="round,pad=0,rounding_size=0.12",
                                        facecolor=LIGHT_BLUE if i % 2 == 0 else LIGHT_ORANGE,
                                        edgecolor=SURFACE, linewidth=1.5))
            ax.text(x + (w - 0.12) / 2, 0.5, s, ha="center", va="center", fontsize=9, family="monospace", color=INK)
            x += w
        max_x = max(max_x, x)
        ax.set_ylim(0, 1)
        blank(ax)
        merges = v - 257
        ax.set_title(f"vocabulary {v} ({merges} merges learned): {len(ids)} tokens",
                     loc="left", color=INK_2, fontsize=10)
    for ax in axes:
        ax.set_xlim(0, max_x + 0.2)
    fig.suptitle(f"The same sentence with more and more BPE merges   (␣ = space, {len(SENTENCE.encode())} bytes)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "bpe_segmentation.png")


def fig_compression():
    sizes = [257, 300, 400, 500, 600, 700]
    held = " ".join(HELD_OUT)
    n_bytes = len(held.encode())
    xs, ys = [], []
    for v in sizes:
        tok = toy_tokenizer(v)
        if xs and tok.vocab_size == xs[-1]:
            break  # the toy corpus ran out of pairs to merge
        xs.append(tok.vocab_size)
        ys.append(n_bytes / len(tok.encode(held)))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=6)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=9, color=INK_2)
    style(ax, "vocabulary size", "bytes per token (higher = shorter sequences)",
          "Bigger vocabulary → fewer tokens per story (toy corpus, unseen stories)")
    ax.set_ylim(0, max(ys) * 1.2)
    fig.tight_layout()
    save(fig, "compression_vs_vocab.png")


# ---------------------------------------------------------------------- #
# Chapter 4: embeddings & positions
# ---------------------------------------------------------------------- #
def fig_embedding_lookup():
    rng = np.random.default_rng(3)
    table = rng.normal(0, 1, (8, 6))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax1.imshow(table, cmap=DIVERGING, vmin=-2.5, vmax=2.5, aspect="auto")
    words = ["<|endoftext|>", "␣the", "␣a", "␣cat", "␣dog", "␣happy", "␣sad", "."]
    ax1.set_yticks(range(8), [f"id {i}  {w}" for i, w in enumerate(words)], fontsize=9, color=INK_2)
    ax1.set_xticks(range(6), [f"d{i}" for i in range(6)], fontsize=9, color=MUTED)
    ax1.add_patch(Rectangle((-0.5, 2.5), 6, 1, fill=False, edgecolor=ORANGE, linewidth=3))
    ax1.set_title("embedding table: one row per token id\n(V rows × d columns, learned)", loc="left",
                  color=INK, fontsize=10)
    for s in ax1.spines.values():
        s.set_visible(False)
    ax2.imshow(table[3:4], cmap=DIVERGING, vmin=-2.5, vmax=2.5, aspect="auto", extent=(-0.5, 5.5, 0, 1))
    for j, val in enumerate(table[3]):
        ax2.text(j, 0.5, f"{val:+.2f}", ha="center", va="center", fontsize=9, color=INK)
    ax2.set_ylim(-1.5, 2.2)
    ax2.set_xlim(-0.6, 5.6)
    ax2.text(2.5, 1.5, "token id 3 (\"␣cat\")  →  its vector", ha="center", color=INK, fontsize=10)
    ax2.text(2.5, -0.7, "the model only ever sees these numbers;\ntraining moves similar words close together",
             ha="center", color=INK_2, fontsize=9)
    blank(ax2)
    fig.tight_layout()
    save(fig, "embedding_lookup.png")


def fig_rope():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.4]})
    theta = 0.45
    v = np.array([1.0, 0.25])
    for p in range(8):
        a = p * theta
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ v
        color = BLUE if p in (0, 1) else (ORANGE if p in (5, 6) else AXIS)
        ax1.annotate("", xy=rot, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
        ax1.text(*(rot * 1.13), f"pos {p}", ha="center", va="center", fontsize=9, color=INK_2)
    ax1.set_xlim(-1.4, 1.4)
    ax1.set_ylim(-1.4, 1.4)
    ax1.set_aspect("equal")
    style(ax1, "", "", "same vector, rotated by its position")
    ax1.text(-1.35, -1.32, "pos 0→1 and pos 5→6 differ by the\nsame angle: attention sees *relative* distance",
             fontsize=8.5, color=INK_2)

    cos, _ = build_rope_cache(64, 64)
    im = ax2.imshow(cos.T.numpy(), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto", origin="lower")
    style(ax2, "position in the sequence", "feature pair (0 = fastest rotation)",
          "cos(angle) for every position and feature pair (real RoPE table)", grid=False)
    cb = fig.colorbar(im, ax=ax2, fraction=0.04)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    save(fig, "rope.png")


# ---------------------------------------------------------------------- #
# Chapter 5: attention
# ---------------------------------------------------------------------- #
def fig_softmax():
    words = ["␣dog", "␣cat", "␣tree", "␣car"]
    scores = np.array([3.0, 2.0, 0.5, -1.0])
    probs = np.exp(scores) / np.exp(scores).sum()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.4))
    ax1.bar(words, scores, color=BLUE, width=0.6)
    for i, s in enumerate(scores):
        ax1.text(i, s + (0.15 if s >= 0 else -0.45), f"{s:+.1f}", ha="center", fontsize=9, color=INK_2)
    ax1.axhline(0, color=AXIS, linewidth=1)
    style(ax1, "", "score (any real number)", "raw scores (\"logits\")")
    ax2.bar(words, probs, color=ORANGE, width=0.6)
    for i, p in enumerate(probs):
        ax2.text(i, p + 0.02, f"{p:.1%}", ha="center", fontsize=9, color=INK_2)
    ax2.set_ylim(0, 1)
    style(ax2, "", "probability", "after softmax: positive, sums to 100%")
    fig.suptitle("softmax(x)ᵢ = eˣⁱ / Σⱼ eˣʲ  turns scores into probabilities", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "softmax.png")


def fig_causal_mask():
    toks = ["<eot>", "Once", "␣upon", "␣a", "␣time", ",", "␣there", "␣was"]
    T = len(toks)
    model = GPT(GPTConfig(block_size=T, n_layer=1, n_head=1, n_embd=8, vocab_size=16))
    mask = model.blocks[0].attn.causal_mask.numpy()  # the real buffer
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.imshow(mask, cmap=LinearSegmentedColormap.from_list("m", [LIGHT_GRAY, BLUE]), vmin=0, vmax=1)
    for i in range(T):
        for j in range(T):
            ax1.text(j, i, "✓" if mask[i, j] else "", ha="center", va="center", color="white", fontsize=11)
    ax1.set_title("causal mask: who may look at whom\n(row = the word doing the looking)", loc="left", color=INK)

    rng = np.random.default_rng(1)
    scores = rng.normal(0, 1.2, (T, T))
    scores[~mask] = -np.inf
    w = np.exp(scores - scores.max(1, keepdims=True))
    w = w / w.sum(1, keepdims=True)
    cmap = SEQUENTIAL.copy()
    cmap.set_bad(LIGHT_GRAY)
    ax2.imshow(np.where(mask, w, np.nan), cmap=cmap, vmin=0, vmax=1)
    for i in range(T):
        for j in range(T):
            if mask[i, j]:
                ax2.text(j, i, f"{w[i, j]:.2f}", ha="center", va="center", fontsize=8,
                         color="white" if w[i, j] > 0.5 else INK)
    ax2.set_title("example attention weights (illustrative numbers)\neach row sums to 1, future = 0", loc="left",
                  color=INK)
    for ax in (ax1, ax2):
        ax.set_xticks(range(T), toks, rotation=45, ha="right", fontsize=9, color=INK_2)
        ax.set_yticks(range(T), toks, fontsize=9, color=INK_2)
        ax.set_xlabel("word being looked at (key)", color=INK_2)
        for s in ax.spines.values():
            s.set_visible(False)
    ax1.set_ylabel("word doing the looking (query)", color=INK_2)
    fig.tight_layout()
    save(fig, "causal_mask.png")


# ---------------------------------------------------------------------- #
# Chapter 6: the block & the whole model
# ---------------------------------------------------------------------- #
def fig_gelu():
    x = torch.linspace(-4, 4, 400)
    gelu = torch.nn.GELU(approximate="tanh")(x)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(x, torch.relu(x), color=AXIS, linewidth=2, label="ReLU = max(0, x)")
    ax.plot(x, gelu, color=BLUE, linewidth=2.2, label="GELU (used here)")
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.axvline(0, color=AXIS, linewidth=0.8)
    style(ax, "input", "output", "Activation functions: the \"bend\" that lets networks learn non-linear things")
    ax.legend(frameon=False, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    save(fig, "gelu.png")


def fig_params():
    model = GPT(GPTConfig())
    groups = {"token embedding (shared with LM head)": 0, "position embedding": 0,
              "attention (6 layers)": 0, "MLP (6 layers)": 0, "LayerNorms": 0}
    for name, p in model.named_parameters():
        if name.startswith("wte"):
            groups["token embedding (shared with LM head)"] += p.numel()
        elif name.startswith("wpe"):
            groups["position embedding"] += p.numel()
        elif ".attn." in name:
            groups["attention (6 layers)"] += p.numel()
        elif ".mlp." in name:
            groups["MLP (6 layers)"] += p.numel()
        else:
            groups["LayerNorms"] += p.numel()
    total = sum(groups.values())
    assert total == model.num_params()["total"]
    names = list(groups)[::-1]
    vals = [groups[n] for n in names]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.barh(names, vals, color=BLUE, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + total * 0.01, i, f"{v:,}  ({v / total:.1%})", va="center", fontsize=9, color=INK_2)
    ax.set_xlim(0, max(vals) * 1.45)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.0f}M"))
    style(ax, "parameters", "", f"Where the {total:,} parameters of the main model live")
    ax.tick_params(axis="y", colors=INK_2)
    fig.tight_layout()
    save(fig, "param_breakdown.png")


# ---------------------------------------------------------------------- #
# Chapter 7: training
# ---------------------------------------------------------------------- #
def fig_memmap_windows():
    fig, ax = plt.subplots(figsize=(12, 2.6))
    n = 120
    for i in range(n):
        ax.add_patch(Rectangle((i, 0), 0.9, 1, facecolor=LIGHT_GRAY, edgecolor=SURFACE))
    starts = [8, 31, 66, 93]
    L = 17
    for k, s in enumerate(starts):
        ax.add_patch(Rectangle((s, 0), L - 0.1, 1, facecolor=SERIES[k], alpha=0.85, edgecolor=SURFACE))
        ax.text(s + L / 2, 1.35, f"window {k + 1}", ha="center", color=INK_2, fontsize=9)
    ax.text(0, -0.7, "train.bin: one long row of token ids (hundreds of millions of them). "
            "Each training batch cuts windows at random places.", color=INK_2, fontsize=9)
    ax.set_xlim(-1, n + 1)
    ax.set_ylim(-1, 1.8)
    blank(ax)
    fig.tight_layout()
    save(fig, "memmap_windows.png")


def fig_xy_shift():
    toks = ["<eot>", "Once", "␣upon", "␣a", "␣time", ",", "␣there", "␣was", "␣a"]
    x, y = toks[:-1], toks[1:]
    fig, ax = plt.subplots(figsize=(12, 3.2))
    for i, t in enumerate(x):
        ax.add_patch(FancyBboxPatch((i * 1.4, 2), 1.2, 0.8, boxstyle="round,pad=0,rounding_size=0.1",
                                    facecolor=LIGHT_BLUE, edgecolor=SURFACE))
        ax.text(i * 1.4 + 0.6, 2.4, t, ha="center", va="center", family="monospace", fontsize=9)
        ax.add_patch(FancyBboxPatch((i * 1.4, 0), 1.2, 0.8, boxstyle="round,pad=0,rounding_size=0.1",
                                    facecolor=LIGHT_ORANGE, edgecolor=SURFACE))
        ax.text(i * 1.4 + 0.6, 0.4, y[i], ha="center", va="center", family="monospace", fontsize=9)
        ax.annotate("", xy=(i * 1.4 + 0.6, 0.85), xytext=(i * 1.4 + 0.6, 1.95),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED))
    ax.text(-0.2, 2.4, "input x", ha="right", va="center", color=INK, fontsize=10)
    ax.text(-0.2, 0.4, "target y", ha="right", va="center", color=INK, fontsize=10)
    ax.text(len(x) * 1.4 / 2, 1.4, "at every position: \"given everything up to here, predict the next token\"",
            ha="center", color=INK_2, fontsize=9, bbox=dict(facecolor=SURFACE, edgecolor="none"))
    ax.set_xlim(-2, len(x) * 1.4)
    ax.set_ylim(-0.3, 3.1)
    blank(ax)
    fig.tight_layout()
    save(fig, "xy_shift.png")


def fig_cross_entropy():
    p = np.logspace(-4, 0, 300)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(p, -np.log(p), color=BLUE, linewidth=2)
    pts = [(1 / 4096, "1/4096: random guess\n(start of training) → 8.32"), (0.1, "10% → 2.30"),
           (0.5, "50% → 0.69"), (0.9, "90% → 0.11")]
    for x, text in pts:
        ax.scatter([x], [-math.log(x)], color=ORANGE, zorder=3, s=40)
        ax.annotate(text, (x, -math.log(x)), xytext=(10, 8), textcoords="offset points", fontsize=9, color=INK_2)
    ax.set_xscale("log")
    style(ax, "probability the model gave to the correct next token (log scale)", "loss = −ln(p)",
          "Cross-entropy loss: small when the model is confident and right")
    fig.tight_layout()
    save(fig, "cross_entropy.png")


def fig_lr_schedule():
    cfg = load_config(ROOT / "configs" / "main.yaml")
    tc = cfg.train
    steps = np.arange(0, tc.max_steps + 1, 10)
    lrs = [get_lr(int(s), tc) for s in steps]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(steps, lrs, color=BLUE, linewidth=2)
    ax.axvspan(0, tc.warmup_steps, color=LIGHT_ORANGE, alpha=0.6, linewidth=0)
    ax.annotate(f"warmup: 0 → {tc.lr:g}\nin {tc.warmup_steps} steps", (tc.warmup_steps, tc.lr),
                xytext=(25, -45), textcoords="offset points", fontsize=9, color=INK_2,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("cosine decay", (tc.max_steps * 0.55, get_lr(int(tc.max_steps * 0.55), tc)), xytext=(12, 10),
                textcoords="offset points", fontsize=9, color=INK_2)
    ax.annotate(f"ends at min_lr = {tc.min_lr:g}", (tc.max_steps, tc.min_lr), xytext=(-240, 70),
                textcoords="offset points", fontsize=9, color=INK_2, arrowprops=dict(arrowstyle="->", color=MUTED))
    style(ax, "optimizer step", "learning rate", "Learning-rate schedule of the main run (from train.get_lr)")
    fig.tight_layout()
    save(fig, "lr_schedule.png")


def fig_fp16():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.axvspan(6.1e-5, 65504, color=LIGHT_BLUE, linewidth=0)
    ax.axvspan(6e-8, 6.1e-5, color=LIGHT_BLUE, alpha=0.4, linewidth=0)
    ax.text(math.sqrt(6.1e-5 * 65504), 2.75, "fp16 can store these (normal range)", ha="center", color=INK_2, fontsize=9)
    ax.text(math.sqrt(6e-8 * 6.1e-5), 2.75, "low precision", ha="center", color=MUTED, fontsize=8)
    ax.text(3e-11, 2.75, "too small → becomes 0", ha="center", color=MUTED, fontsize=8)
    grads = np.array([2e-9, 1e-8, 4e-8, 3e-7, 5e-6, 2e-4])
    scale = 65536
    for g in grads:
        lost = g < 6e-8
        ax.scatter([g], [2], s=60, marker="x" if lost else "o", color=ORANGE if lost else BLUE, zorder=3)
        ax.scatter([g * scale], [1], s=60, color=BLUE, zorder=3)
        ax.annotate("", xy=(g * scale, 1.12), xytext=(g, 1.88), arrowprops=dict(arrowstyle="->", color=AXIS))
    ax.set_xscale("log")
    ax.set_xlim(1e-12, 1e6)
    ax.set_ylim(0.5, 3.1)
    ax.set_yticks([1, 2], [f"after loss scaling\n(× {scale:,})", "small gradients\n(before scaling)"], color=INK_2)
    style(ax, "size of the number (log scale)", "", "Why fp16 needs a GradScaler: tiny gradients would vanish (✕)")
    ax.grid(False)
    fig.tight_layout()
    save(fig, "fp16_scaling.png")


# ---------------------------------------------------------------------- #
# Chapter 8: generation
# ---------------------------------------------------------------------- #
def fig_sampling():
    words = ["␣the", "␣a", "␣happy", "␣big", "␣little", "␣dog", "␣sad", "␣red", "␣tree", "␣sky"]
    logits = torch.tensor([3.0, 2.6, 2.0, 1.7, 1.5, 0.8, 0.5, 0.2, -0.3, -0.8])
    n = 20000
    g = torch.Generator().manual_seed(0)

    def freqs(**kw):
        samples = sample_next_token(logits.repeat(n, 1), generator=g, **kw)[:, 0]
        return torch.bincount(samples, minlength=len(words)).float() / n

    settings = [
        ("plain sampling (temperature 1.0)", dict(temperature=1.0)),
        ("temperature 0.5: sharper, safer", dict(temperature=0.5)),
        ("temperature 1.5: flatter, wilder", dict(temperature=1.5)),
        ("greedy: always the top token", dict(greedy=True)),
        ("top-k = 3: only the 3 best", dict(temperature=1.0, top_k=3)),
        ("top-p = 0.8: smallest set with 80%", dict(temperature=1.0, top_p=0.8)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharey=True)
    for ax, (title, kw) in zip(axes.flat, settings):
        f = freqs(**kw).numpy()
        colors = [BLUE if v > 0 else LIGHT_GRAY for v in f]
        ax.bar(range(len(words)), np.maximum(f, 0.004), color=colors, width=0.7)
        ax.set_xticks(range(len(words)), words, rotation=45, ha="right", fontsize=8.5, color=INK_2)
        style(ax, "", "how often it is picked", title)
        ax.set_ylim(0, 1.05)
    fig.suptitle("Decoding strategies on the same next-token scores (20,000 draws with model/generate.py)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    save(fig, "sampling_strategies.png")


def fig_kv_cache_work():
    t = np.arange(1, 257)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8))
    ax1.plot(t, t, color=ORANGE, linewidth=2, label="without cache")
    ax1.plot(t, np.ones_like(t), color=BLUE, linewidth=2, label="with KV cache")
    label_end(ax1, t[-1], t[-1], "without cache: t tokens")
    label_end(ax1, t[-1], 1, "with cache: 1 token", dy=8)
    style(ax1, "generation step t", "tokens pushed through the network", "work for ONE new token")
    ax2.plot(t, np.cumsum(t), color=ORANGE, linewidth=2, label="without cache")
    ax2.plot(t, np.cumsum(np.ones_like(t)), color=BLUE, linewidth=2, label="with KV cache")
    label_end(ax2, t[-1], np.cumsum(t)[-1], f"{np.cumsum(t)[-1]:,}")
    label_end(ax2, t[-1], t[-1], f"{t[-1]:,}", dy=8)
    style(ax2, "generation step t", "total tokens processed so far", "total work for a whole story")
    for ax in (ax1, ax2):
        ax.legend(frameon=False, labelcolor=INK_2, loc="upper left")
        ax.set_xlim(0, 340)
    fig.tight_layout()
    save(fig, "kv_cache_work.png")


# ---------------------------------------------------------------------- #
# Chapter 9: evaluation
# ---------------------------------------------------------------------- #
def fig_perplexity():
    loss = np.linspace(0, 8.4, 300)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(loss, np.exp(loss), color=BLUE, linewidth=2)
    for l, text in [(math.log(4096), "8.32 → 4096\n(uniform guess over 4096 tokens)"), (2.0, "2.0 → 7.4"), (1.0, "1.0 → 2.7")]:
        ax.scatter([l], [math.exp(l)], color=ORANGE, s=40, zorder=3)
        ax.annotate(text, (l, math.exp(l)), xytext=(-215 if l > 5 else 12, -12 if l > 5 else -14),
                    textcoords="offset points", fontsize=9, color=INK_2)
    ax.set_yscale("log")
    style(ax, "loss (nats per token)", "perplexity = e^loss (log scale)",
          "Perplexity ≈ \"how many tokens the model is choosing between\"")
    fig.tight_layout()
    save(fig, "perplexity.png")


def main():
    torch.manual_seed(0)
    print("Generating tutorial figures ...")
    for fn in [fig_gradient_descent, fig_curve_shapes, fig_bpe_segmentation, fig_compression,
               fig_embedding_lookup, fig_rope, fig_softmax, fig_causal_mask, fig_gelu, fig_params,
               fig_memmap_windows, fig_xy_shift, fig_cross_entropy, fig_lr_schedule, fig_fp16,
               fig_sampling, fig_kv_cache_work, fig_perplexity]:
        fn()


if __name__ == "__main__":
    main()
