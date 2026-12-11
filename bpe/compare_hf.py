"""Compare the from-scratch tokenizer with Hugging Face ``tokenizers`` (Rust BPE).

Both are trained on the *same* random sample of TinyStories training text,
with the same vocabulary size and the GPT-2 byte-level pre-tokenizer, then
measured on held-out validation stories:

* **compression**: UTF-8 bytes per token (higher = fewer tokens per story)
* **training time**
* **encoding throughput** (MB/s): ours single-process (cold and warm cache)
  and multi-process, HF's batched multi-threaded encoder
* **vocabulary overlap**: fraction of identical tokens

Usage::

    python -m bpe.compare_hf --vocab_size 4096 --train_mb 64

Writes ``$MINIGPT_RESULTS/tokenizer_comparison.{md,json}``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

from bpe.tokenizer import EOT_TOKEN, ByteBPETokenizer
from utils.paths import results_root


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable-character map, used by HF ByteLevel.

    HF stores tokens as strings where each byte is shown as a visible
    Unicode character. We need the inverse to compare its vocabulary with
    ours (raw bytes).
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def train_hf(texts: list[str], vocab_size: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    # use_regex=True applies the same GPT-2 split pattern as ours.
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes, like ours
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


_POOL_TOK = None


def _pool_init(path):
    global _POOL_TOK
    _POOL_TOK = ByteBPETokenizer.load(path)


def _pool_encode(texts):
    return sum(len(_POOL_TOK.encode_ordinary(t)) for t in texts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vocab_size", type=int, default=4096)
    p.add_argument("--train_mb", type=float, default=64.0)
    p.add_argument("--eval_stories", type=int, default=20000, help="Validation stories used for measurement")
    p.add_argument("--num_workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from data.prepare import clean, load_tinystories, sample_texts_by_size

    train_split, val_split = load_tinystories()
    train_texts = sample_texts_by_size(train_split, args.train_mb, seed=args.seed)
    n_eval = min(args.eval_stories, len(val_split))
    eval_texts = [t for t in (clean(x) for x in val_split.select(range(n_eval))["text"]) if t]
    eval_bytes = sum(len(t.encode("utf-8")) for t in eval_texts)
    eval_mb = eval_bytes / 1e6
    print(f"[compare] train sample: {len(train_texts):,} stories; eval: {len(eval_texts):,} stories ({eval_mb:.1f} MB)")

    # ---- Ours ---------------------------------------------------------------
    t0 = time.time()
    ours = ByteBPETokenizer()
    ours.train(train_texts, args.vocab_size, special_tokens=[EOT_TOKEN], verbose=True)
    ours_train_s = time.time() - t0

    t0 = time.time()
    ours_tokens = sum(len(ours.encode_ordinary(t)) for t in eval_texts)
    ours_cold_s = time.time() - t0
    t0 = time.time()
    sum(len(ours.encode_ordinary(t)) for t in eval_texts)  # cache already warm
    ours_warm_s = time.time() - t0

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tok.json")
        ours.save(path)
        ctx = mp.get_context("fork") if sys.platform.startswith("linux") else mp.get_context()
        chunks = [eval_texts[i:i + 1000] for i in range(0, len(eval_texts), 1000)]
        with ctx.Pool(args.num_workers, initializer=_pool_init, initargs=(path,)) as pool:
            t0 = time.time()
            mp_tokens = sum(pool.imap(_pool_encode, chunks))
            ours_mp_s = time.time() - t0
    assert mp_tokens == ours_tokens

    # Lossless round trip on the evaluation text.
    roundtrip_ok = all(ours.decode(ours.encode_ordinary(t)) == t for t in eval_texts[:2000])

    # ---- Hugging Face -------------------------------------------------------------
    t0 = time.time()
    hf = train_hf(train_texts, args.vocab_size)
    hf_train_s = time.time() - t0
    t0 = time.time()
    hf_tokens = sum(len(e.ids) for e in hf.encode_batch(eval_texts))
    hf_s = time.time() - t0

    # ---- Vocabulary overlap -------------------------------------------------------
    byte_decoder = {c: b for b, c in bytes_to_unicode().items()}
    hf_vocab = set()
    for token in hf.get_vocab():
        if token == EOT_TOKEN:
            continue
        hf_vocab.add(bytes(byte_decoder[ch] for ch in token))
    ours_vocab = {ours.vocab[i] for i in range(256 + len(ours.merges))}
    overlap = len(ours_vocab & hf_vocab) / len(ours_vocab)

    res = {
        "vocab_size": args.vocab_size,
        "train_mb": args.train_mb,
        "eval_stories": len(eval_texts),
        "eval_mb": eval_mb,
        "ours": {
            "train_seconds": ours_train_s,
            "bytes_per_token": eval_bytes / ours_tokens,
            "tokens": ours_tokens,
            "encode_mb_per_s_cold": eval_mb / ours_cold_s,
            "encode_mb_per_s_warm": eval_mb / ours_warm_s,
            "encode_mb_per_s_multiprocess": eval_mb / ours_mp_s,
            "num_workers": args.num_workers,
            "roundtrip_ok": roundtrip_ok,
        },
        "hf": {
            "train_seconds": hf_train_s,
            "bytes_per_token": eval_bytes / hf_tokens,
            "tokens": hf_tokens,
            "encode_mb_per_s_batch": eval_mb / hf_s,
        },
        "vocab_overlap": overlap,
    }
    out = results_root()
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer_comparison.json").write_text(json.dumps(res, indent=2))
    o, h = res["ours"], res["hf"]
    md = [
        f"Vocabulary {args.vocab_size}, both trained on the same {args.train_mb:.0f} MB sample; "
        f"measured on {len(eval_texts):,} validation stories ({eval_mb:.1f} MB).",
        "",
        "| Metric | Ours (pure Python) | HF `tokenizers` (Rust) |",
        "|---|---|---|",
        f"| Compression (bytes / token) | {o['bytes_per_token']:.3f} | {h['bytes_per_token']:.3f} |",
        f"| Tokens on eval set | {o['tokens']:,} | {h['tokens']:,} |",
        f"| Training time | {o['train_seconds']:.1f} s | {h['train_seconds']:.1f} s |",
        f"| Encode speed | {o['encode_mb_per_s_cold']:.2f} MB/s (1 proc, cold cache) · "
        f"{o['encode_mb_per_s_warm']:.2f} MB/s (warm) · {o['encode_mb_per_s_multiprocess']:.2f} MB/s "
        f"({o['num_workers']} procs) | {h['encode_mb_per_s_batch']:.2f} MB/s (batched, multi-threaded) |",
        f"| Vocabulary overlap | {overlap:.1%} of our tokens also in HF's vocabulary | |",
        f"| Lossless round trip | {'yes' if roundtrip_ok else 'NO'} | |",
    ]
    (out / "tokenizer_comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
