"""Download TinyStories, train the BPE tokenizer and tokenize both splits.

Usage::

    python -m data.prepare --vocab_size 4096
    python -m data.prepare --vocab_size 1024 --max_train_stories 600000   # ablation subset

Output, in ``$MINIGPT_DATA/tinystories_v{V}/`` unless ``--out_dir`` is given::

    tokenizer.json   the trained tokenizer
    train.bin        uint16 token ids, "EOT story EOT story ..."
    val.bin
    meta.json        vocab size, token/byte/story counts (written last = "done" marker)

``--backup_dir`` (e.g. a Google Drive folder) caches the finished dataset:
if the backup already holds it, it's copied instead of rebuilt; otherwise
the fresh result is copied there. A new Colab session then only needs a
~1 minute copy instead of a ~20 minute rebuild.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np

from bpe import EOT_TOKEN, ByteBPETokenizer
from utils.paths import dataset_dir

HF_DATASET = "roneneldan/TinyStories"
REQUIRED_FILES = ("tokenizer.json", "train.bin", "val.bin", "meta.json")


# ---------------------------------------------------------------------- #
# Loading
# ---------------------------------------------------------------------- #
def load_tinystories():
    """Download (or load from the HF cache) the TinyStories train/validation splits."""
    from datasets import load_dataset  # imported lazily: tests don't need it

    ds = load_dataset(HF_DATASET)
    return ds["train"], ds["validation"]


def clean(text: str) -> str:
    """Normalise one story. We only strip surrounding whitespace so the text stays close to the source."""
    return text.strip()


def sample_texts_by_size(split, target_mb: float, seed: int = 0) -> list[str]:
    """Randomly sample stories until their UTF-8 size reaches ``target_mb`` megabytes.

    The tokenizer only needs a representative subset: merge statistics
    converge long before the full 2 GB, and training cost grows with the
    number of unique chunks.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(split))
    target = int(target_mb * 1024 * 1024)
    texts: list[str] = []
    total = 0
    # Fetch in blocks: arrow random access is much faster in bulk.
    block = 20_000
    for b0 in range(0, len(order), block):
        for t in split.select(order[b0 : b0 + block].tolist())["text"]:
            t = clean(t)
            if not t:
                continue
            texts.append(t)
            total += len(t.encode("utf-8"))
            if total >= target:
                return texts
    return texts


# ---------------------------------------------------------------------- #
# Parallel encoding
# ---------------------------------------------------------------------- #
_WORKER_TOKENIZER: Optional[ByteBPETokenizer] = None


def _init_worker(tokenizer_path: str) -> None:
    """Load the tokenizer once per worker. Each worker builds its own chunk cache."""
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = ByteBPETokenizer.load(tokenizer_path)


def _encode_batch(texts: list[str]) -> tuple[np.ndarray, int, int]:
    """Encode a batch of stories as ``[EOT] + tokens`` each.

    Returns:
        (uint16 token array, number of bytes, number of stories). Bytes count
        the UTF-8 story text plus one byte per story for the separator, so
        that bits-per-byte charges the EOT prediction the same way for every
        tokenizer.
    """
    tok = _WORKER_TOKENIZER
    eot = tok.eot_token_id
    ids: list[int] = []
    n_bytes = 0
    n_docs = 0
    for t in texts:
        t = clean(t)
        if not t:
            continue
        ids.append(eot)
        ids.extend(tok.encode_ordinary(t))
        n_bytes += len(t.encode("utf-8")) + 1
        n_docs += 1
    return np.asarray(ids, dtype=np.uint16), n_bytes, n_docs


def _iter_text_batches(split, batch_size: int, max_stories: Optional[int]) -> Iterator[list[str]]:
    n = len(split) if max_stories is None else min(max_stories, len(split))
    for b0 in range(0, n, batch_size):
        yield split.select(range(b0, min(b0 + batch_size, n)))["text"]


def encode_split(
    batches: Iterable[list[str]],
    n_batches: int,
    tokenizer_path: Path,
    out_path: Path,
    num_workers: int,
    desc: str,
) -> dict:
    """Tokenize all batches in parallel and stream the result to ``out_path``.

    ``imap`` (ordered) keeps stories in their original order, so the output
    is deterministic regardless of worker count. Results are appended to the
    file as they arrive and never accumulate in RAM.
    """
    from tqdm import tqdm

    tmp_path = out_path.with_suffix(".bin.tmp")
    n_tokens = n_bytes = n_docs = 0
    t0 = time.time()
    with open(tmp_path, "wb") as f:
        if num_workers <= 1:
            _init_worker(str(tokenizer_path))
            results = map(_encode_batch, batches)
            pool = None
        else:
            # "fork" is cheapest on Linux (Colab), but fall back to the
            # platform default elsewhere.
            ctx = mp.get_context("fork") if sys.platform.startswith("linux") else mp.get_context()
            pool = ctx.Pool(num_workers, initializer=_init_worker, initargs=(str(tokenizer_path),))
            results = pool.imap(_encode_batch, batches, chunksize=1)
        try:
            for arr, nb, nd in tqdm(results, total=n_batches, desc=desc, unit="batch"):
                f.write(arr.tobytes())
                n_tokens += len(arr)
                n_bytes += nb
                n_docs += nd
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    os.replace(tmp_path, out_path)  # atomic: no half-written .bin under the final name
    elapsed = time.time() - t0
    print(f"[prepare] {desc}: {n_docs:,} stories, {n_tokens:,} tokens, {n_bytes / 1e6:.1f} MB "
          f"in {elapsed:.0f}s ({n_bytes / 1e6 / max(elapsed, 1e-9):.1f} MB/s)")
    return {"n_tokens": n_tokens, "n_bytes": n_bytes, "n_docs": n_docs, "encode_seconds": elapsed}


# ---------------------------------------------------------------------- #
# Backup helpers
# ---------------------------------------------------------------------- #
def is_complete(d: Path) -> bool:
    return all((d / f).exists() for f in REQUIRED_FILES)


def copy_dataset(src: Path, dst: Path) -> None:
    """Copy a prepared dataset directory; meta.json last so a partial copy never looks complete."""
    dst.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_FILES:  # meta.json is last in REQUIRED_FILES
        print(f"[prepare] copying {src / name} -> {dst / name}")
        shutil.copyfile(src / name, dst / name)


# ---------------------------------------------------------------------- #
def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vocab_size", type=int, default=4096)
    p.add_argument("--tokenizer_train_mb", type=float, default=64.0,
                   help="Megabytes of randomly sampled training stories used to learn merges.")
    p.add_argument("--max_train_stories", type=int, default=None,
                   help="Only tokenize the first N training stories (useful for ablations / quick tests).")
    p.add_argument("--num_workers", type=int, default=max(1, (os.cpu_count() or 2)))
    p.add_argument("--batch_stories", type=int, default=2000, help="Stories per worker task.")
    p.add_argument("--out_dir", type=str, default=None, help="Default: $MINIGPT_DATA/tinystories_v{V}")
    p.add_argument("--backup_dir", type=str, default=None,
                   help="Folder (e.g. on Google Drive) to restore from / save to.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="Rebuild even if the output exists.")
    args = p.parse_args(argv)

    if args.vocab_size > 65535:
        raise ValueError("token ids are stored as uint16; vocab_size must be <= 65535")

    out_dir = Path(args.out_dir) if args.out_dir else dataset_dir(args.vocab_size)
    backup = Path(args.backup_dir) / out_dir.name if args.backup_dir else None

    if is_complete(out_dir) and not args.force:
        print(f"[prepare] {out_dir} already complete; nothing to do (use --force to rebuild).")
        if backup is not None and not is_complete(backup):
            copy_dataset(out_dir, backup)
        return
    if backup is not None and is_complete(backup) and not args.force:
        print(f"[prepare] restoring from backup {backup}")
        copy_dataset(backup, out_dir)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prepare] loading {HF_DATASET} ...")
    train_split, val_split = load_tinystories()
    print(f"[prepare] train: {len(train_split):,} stories, validation: {len(val_split):,} stories")

    # 1. Train the tokenizer on a random subset of the *training* split only
    #    (never validation), so the val measurements stay honest.
    print(f"[prepare] sampling {args.tokenizer_train_mb} MB of training text for the tokenizer ...")
    texts = sample_texts_by_size(train_split, args.tokenizer_train_mb, seed=args.seed)
    print(f"[prepare] training BPE (vocab_size={args.vocab_size}) on {len(texts):,} stories ...")
    t0 = time.time()
    tok = ByteBPETokenizer()
    tok.train(texts, vocab_size=args.vocab_size, special_tokens=[EOT_TOKEN], verbose=True)
    tok_seconds = time.time() - t0
    if tok.vocab_size != args.vocab_size:
        print(f"[prepare] WARNING: ran out of merges, vocab_size={tok.vocab_size}")
    tok_path = out_dir / "tokenizer.json"
    tok.save(tok_path)
    print(f"[prepare] tokenizer trained in {tok_seconds:.0f}s -> {tok_path}")
    del texts

    # 2. Tokenize both splits.
    splits_meta = {}
    for name, split, max_stories in (("val", val_split, None), ("train", train_split, args.max_train_stories)):
        n = len(split) if max_stories is None else min(max_stories, len(split))
        n_batches = (n + args.batch_stories - 1) // args.batch_stories
        splits_meta[name] = encode_split(
            _iter_text_batches(split, args.batch_stories, max_stories),
            n_batches,
            tok_path,
            out_dir / f"{name}.bin",
            args.num_workers,
            desc=f"encode {name}",
        )

    # 3. Metadata, written last (doubles as the "complete" marker).
    meta = {
        "dataset": HF_DATASET,
        "vocab_size": tok.vocab_size,
        "eot_token_id": tok.eot_token_id,
        "dtype": "uint16",
        "tokenizer_train_mb": args.tokenizer_train_mb,
        "tokenizer_train_seconds": tok_seconds,
        "max_train_stories": args.max_train_stories,
        "splits": splits_meta,
        "bytes_note": "n_bytes = UTF-8 bytes of each story + 1 per story for the <|endoftext|> separator",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    for name, m in splits_meta.items():
        print(f"[prepare] {name}: {m['n_bytes'] / m['n_tokens']:.3f} bytes/token")

    if backup is not None:
        copy_dataset(out_dir, backup)
    print("[prepare] done.")


if __name__ == "__main__":
    main()
