"""Small helpers shared by every course notebook.

You don't need to understand this file to follow the course, but nothing
here is magic either:

* ``show(path, start, end)`` prints real lines of a project file, with line
  numbers, so the lessons always display the current code.
* ``use_workspace()`` sends all data/runs/results produced by the lessons to
  ``course/_work/`` so your real experiments are never touched.
* ``toy_stories()`` writes simple template stories, so everything can be
  trained on a laptop CPU in seconds instead of hours on a GPU.
* ``make_toy_dataset()`` runs the project's real ``data/prepare.py`` on those
  toy stories instead of downloading TinyStories.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "course" / "_work"


# ---------------------------------------------------------------------- #
# Showing code
# ---------------------------------------------------------------------- #
def show(path: str, start: int, end: int) -> None:
    """Print lines ``start``..``end`` (inclusive, 1-based) of a project file."""
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    end = min(end, len(lines))
    print(f"📄 {path}  (lines {start}-{end})")
    print("─" * 78)
    for n in range(start, end + 1):
        print(f"{n:4d} │ {lines[n - 1]}")
    print("─" * 78)


def show_cell(path: str, index: int) -> None:
    """Print one cell of a notebook (``index`` counts from 0)."""
    cells = json.loads((ROOT / path).read_text(encoding="utf-8"))["cells"]
    cell = cells[index]
    print(f"📓 {path}  cell {index}  ({cell['cell_type']})")
    print("─" * 78)
    print("".join(cell["source"]))
    print("─" * 78)


def figure(name: str, width: int = 900):
    """Display one of the tutorial figures from ``docs/images``."""
    from IPython.display import Image, display

    display(Image(filename=str(ROOT / "docs" / "images" / name), width=width))


# ---------------------------------------------------------------------- #
# A private workspace for the course
# ---------------------------------------------------------------------- #
def use_workspace() -> Path:
    """Point the project's path variables at ``course/_work`` and return it."""
    os.environ["MINIGPT_DATA"] = str(WORK / "data")
    os.environ["MINIGPT_RUNS"] = str(WORK / "runs")
    os.environ["MINIGPT_RESULTS"] = str(WORK / "results")
    WORK.mkdir(parents=True, exist_ok=True)
    return WORK


# ---------------------------------------------------------------------- #
# Toy stories: tiny, predictable, quick to learn
# ---------------------------------------------------------------------- #
GIRLS = ["Lily", "Mia", "Sue", "Anna", "Lucy", "Emma", "Zoe", "Rose"]
BOYS = ["Tom", "Ben", "Sam", "Jack", "Tim", "Max", "Leo", "Joe"]
PETS = ["dog", "cat", "bird", "fish", "bunny", "duck"]
PLACES = ["park", "garden", "beach", "forest", "farm", "yard"]
THINGS = ["red ball", "big kite", "toy car", "blue hat", "shiny stone", "little boat", "yellow balloon", "doll"]
HELPERS = ["mom", "dad", "friend", "grandma", "teacher"]


def _story(rng: random.Random) -> str:
    girl = rng.random() < 0.5
    name = rng.choice(GIRLS if girl else BOYS)
    he, his, him = ("she", "her", "her") if girl else ("he", "his", "him")
    He, His = he.capitalize(), his.capitalize()
    pet, place, thing, helper = rng.choice(PETS), rng.choice(PLACES), rng.choice(THINGS), rng.choice(HELPERS)
    kind = rng.randrange(4)
    if kind == 0:
        return (f"Once upon a time, there was a little {'girl' if girl else 'boy'} named {name}. "
                f"{He} loved to play in the {place} with {his} {thing}. One day, the {thing} was lost. "
                f"{name} was sad. {His} {helper} helped {him} look for it. "
                f"They found the {thing} under a tree. {name} was very happy. The end.")
    if kind == 1:
        return (f"{name} had a {pet}. The {pet} liked to run and jump. One day, the {pet} ran to the {place}. "
                f"{name} ran after it. \"Come back!\" {he} said. The {pet} came back and {name} gave it a hug. "
                f"They went home together. The end.")
    if kind == 2:
        return (f"One day, {name} went to the {place} with {his} {helper}. {He} saw a {thing}. "
                f"\"Can I have it?\" {name} asked. \"Yes, but you must share,\" said {his} {helper}. "
                f"{name} shared the {thing} with a new friend. They played all day and were happy. The end.")
    return (f"{name} was scared of the dark. One night, {his} {pet} was scared too. "
            f"{name} held the {pet} and said, \"Do not be scared.\" {He} turned on a little light. "
            f"The {pet} was not scared anymore, and {name} was brave. They slept well. The end.")


def toy_stories(n: int, seed: int = 0) -> list[str]:
    """Return ``n`` template-generated children's stories (deterministic for a seed)."""
    rng = random.Random(seed)
    return [_story(rng) for _ in range(n)]


def toy_splits(n_train: int = 4000, n_val: int = 400):
    """Toy stories as Hugging Face ``Dataset`` objects, shaped like the real TinyStories splits."""
    from datasets import Dataset

    train = Dataset.from_dict({"text": toy_stories(n_train, seed=1)})
    val = Dataset.from_dict({"text": toy_stories(n_val, seed=2)})
    return train, val


def make_toy_dataset(vocab_size: int = 512, n_train: int = 4000, n_val: int = 400,
                     num_workers: int = 1, force: bool = False) -> Path:
    """Build ``$MINIGPT_DATA/tinystories_v{vocab_size}`` with the REAL data/prepare.py.

    Only the download is replaced: ``load_tinystories`` returns our toy stories
    as Hugging Face ``Dataset`` objects, exactly the type the real function returns.
    """
    import data.prepare as prep
    from utils.paths import dataset_dir

    use_workspace()
    original = prep.load_tinystories
    prep.load_tinystories = lambda: toy_splits(n_train, n_val)
    try:
        args = ["--vocab_size", str(vocab_size), "--tokenizer_train_mb", "0.2",
                "--num_workers", str(num_workers), "--batch_stories", "500"]
        if force:
            args.append("--force")
        prep.main(args)
    finally:
        prep.load_tinystories = original
    return dataset_dir(vocab_size)


TOY_CONFIG = "course/configs/toy.yaml"
