"""Tokenizer: lossless round trip, special tokens, persistence, and BPE correctness."""

from __future__ import annotations

import random
from collections import Counter

import pytest
import regex as re

from bpe.tokenizer import EOT_TOKEN, GPT2_SPLIT_PATTERN, ByteBPETokenizer, _merge_pair

# Code-point ranges to sample from: ASCII, Latin, Greek, Cyrillic, CJK,
# Arabic, emoji, plus whitespace. Surrogates (U+D800-DFFF) are excluded since
# they aren't valid in UTF-8 strings.
RANGES = [(0x20, 0x7E), (0xA0, 0x24F), (0x370, 0x3FF), (0x400, 0x4FF), (0x4E00, 0x4FFF),
          (0x600, 0x6FF), (0x1F300, 0x1F64F)]


def random_unicode(rng: random.Random, n: int) -> str:
    chars = []
    for _ in range(n):
        r = rng.random()
        if r < 0.1:
            chars.append(rng.choice([" ", "\n", "\t", "  "]))
        else:
            lo, hi = rng.choice(RANGES)
            chars.append(chr(rng.randint(lo, hi)))
    return "".join(chars)


STORY = ("Once upon a time, there was a little girl named Lily. She loved to play outside "
         "with her dog Max. One day, they found a big red ball in the park! \"Look!\" said Lily. ")


@pytest.fixture(scope="module")
def tok():
    rng = random.Random(0)
    texts = [STORY * 3] * 20 + [random_unicode(rng, 300) for _ in range(30)]
    t = ByteBPETokenizer()
    t.train(texts, vocab_size=512, special_tokens=[EOT_TOKEN])
    return t


def test_vocab_size_and_special_id(tok):
    assert tok.vocab_size == 512
    assert tok.eot_token_id == 511
    assert len(tok.merges) == 512 - 256 - 1


def test_roundtrip_random_unicode(tok):
    rng = random.Random(123)
    for _ in range(200):
        s = random_unicode(rng, rng.randint(0, 200))
        assert tok.decode(tok.encode(s)) == s


def test_roundtrip_with_special_tokens(tok):
    rng = random.Random(7)
    for _ in range(50):
        parts = [random_unicode(rng, rng.randint(0, 50)) for _ in range(rng.randint(1, 5))]
        s = EOT_TOKEN.join(parts)
        ids = tok.encode(s, allowed_special="all")
        assert ids.count(tok.eot_token_id) == len(parts) - 1
        assert tok.decode(ids) == s


def test_special_tokens_modes(tok):
    s = f"hi{EOT_TOKEN}there"
    assert tok.eot_token_id not in tok.encode(s, allowed_special="none")
    assert tok.decode(tok.encode(s, allowed_special="none")) == s
    assert tok.encode_ordinary(s) == tok.encode(s, allowed_special="none")
    with pytest.raises(ValueError):
        tok.encode(s, allowed_special="none_raise")


def test_compresses_training_text(tok):
    ids = tok.encode(STORY)
    assert len(ids) < len(STORY.encode("utf-8")) / 2  # merges were learned on this text


def test_save_load_identical(tok, tmp_path):
    path = tmp_path / "tok.json"
    tok.save(path)
    tok2 = ByteBPETokenizer.load(path)
    assert tok2.merges == tok.merges
    assert tok2.special_tokens == tok.special_tokens
    assert tok2.vocab == tok.vocab
    s = STORY + EOT_TOKEN + "Привет 🙂"
    assert tok2.encode(s) == tok.encode(s)


def test_cache_does_not_change_result(tok):
    t = ByteBPETokenizer()
    t.merges, t.vocab, t.special_tokens = tok.merges, tok.vocab, tok.special_tokens
    cold = t.encode_ordinary(STORY)
    warm = t.encode_ordinary(STORY)
    assert cold == warm == tok.encode_ordinary(STORY)


def test_incremental_trainer_matches_brute_force():
    """The fast incremental trainer must learn the same merges as naive BPE that recounts every step."""
    rng = random.Random(1)
    words = "the cat sat on a mat Lily Tom dog ran fast big red ball happy sad".split()
    texts = [" ".join(rng.choice(words) for _ in range(100)) + "." for _ in range(50)]
    n_merges = 60
    fast = ByteBPETokenizer()
    fast.train(texts, vocab_size=256 + n_merges, special_tokens=[])

    counts = Counter()
    for t in texts:
        counts.update(re.findall(GPT2_SPLIT_PATTERN, t))
    seqs = {w: list(w.encode("utf-8")) for w in counts}
    ref = []
    for k in range(n_merges):
        pc = Counter()
        for w, ids in seqs.items():
            for pair in zip(ids, ids[1:]):
                pc[pair] += counts[w]
        if not pc:
            break
        top = max(pc.values())
        best = min(p for p, c in pc.items() if c == top)  # same tie-break as the heap
        ref.append(best)
        seqs = {w: _merge_pair(ids, best, 256 + k) for w, ids in seqs.items()}

    learned = [pair for pair, _ in sorted(fast.merges.items(), key=lambda kv: kv[1])]
    assert learned == ref
