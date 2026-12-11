"""Byte-level BPE tokenizer, written from scratch.

This follows the GPT-2 recipe (Radford et al., 2019), with BPE itself from
Sennrich et al. (2016):

1. **Pre-tokenization.** Text is split into chunks ("pre-tokens") with the
   GPT-2 regex. Merges never cross chunk boundaries, so "dog." and "dog!"
   share the token for "dog" instead of the vocabulary filling up with
   every word+punctuation combination.
2. **Byte-level base vocabulary.** Each chunk is UTF-8 encoded, and the 256
   possible byte values are the initial tokens. Any string can be encoded
   (no "unknown" token is needed) and decoding is lossless.
3. **Merges.** Training repeatedly finds the most frequent adjacent pair of
   tokens and merges it into a new token. Encoding replays the learned
   merges in the order they were learned.
4. **Special tokens.** Strings like ``<|endoftext|>`` get reserved ids at the
   end of the vocabulary and are never produced by merging.

Two engineering details make this fast enough for ~100 MB of training text
and the full ~2 GB TinyStories corpus in pure Python:

* Training works on *unique* pre-tokens weighted by their counts. TinyStories
  has a small vocabulary, so 64 MB of text has only tens of thousands of
  unique chunks. Pair counts are updated incrementally, touching only the
  words that contain the merged pair, and the best pair is found with a
  lazy max-heap instead of a full scan every step.
* Encoding caches the token ids of every chunk it has seen. After a few
  thousand stories almost every chunk is a cache hit, so encoding costs
  about one regex pass plus a dict lookup per word.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional, Union

import regex as re  # the `regex` module supports \p{L} / \p{N} Unicode classes

# The GPT-2 split pattern: contractions, runs of letters, runs of digits, runs
# of other symbols, each optionally preceded by one space; then whitespace.
# `\s+(?!\S)` keeps the final space of a whitespace run attached to the next
# word, so " dog" (leading space) is a single chunk.
GPT2_SPLIT_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

EOT_TOKEN = "<|endoftext|>"

FORMAT_VERSION = "minigpt-bpe-v1"


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` in ``ids`` with ``new_id``.

    Scans left to right, so "a a a" with pair (a, a) becomes "X a". This
    matches how encoding replays merges.
    """
    out = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteBPETokenizer:
    """A GPT-2-style byte-level BPE tokenizer.

    Example:
        >>> tok = ByteBPETokenizer()
        >>> tok.train(["the cat sat on the mat"] * 100, vocab_size=300)
        >>> ids = tok.encode("the cat<|endoftext|>")
        >>> tok.decode(ids)
        'the cat<|endoftext|>'

    Attributes:
        merges: Maps a pair of token ids to the id of the merged token. Ids are
            assigned in training order (256, 257, ...), so a lower id also
            means higher merge priority during encoding.
        special_tokens: Maps a special-token string to its id.
        vocab: Maps every id to the bytes it decodes to.
    """

    def __init__(self, pattern: str = GPT2_SPLIT_PATTERN):
        self.pattern = pattern
        self._compiled_pattern = re.compile(pattern)
        self.merges: dict[tuple[int, int], int] = {}
        self.special_tokens: dict[str, int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._special_pattern: Optional[re.Pattern] = None
        # Per-instance cache: chunk string -> list of token ids. Each worker
        # process gets its own copy, which is fine because merges are read-only.
        self._cache: dict[str, list[int]] = {}
        self._cache_max_size = 1_000_000

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        """Total number of ids: 256 bytes + merges + special tokens."""
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eot_token_id(self) -> int:
        """Id of ``<|endoftext|>``, used as the document separator / BOS token."""
        return self.special_tokens[EOT_TOKEN]

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train(
        self,
        texts: Union[str, Iterable[str]],
        vocab_size: int,
        special_tokens: Iterable[str] = (EOT_TOKEN,),
        verbose: bool = False,
    ) -> None:
        """Learn BPE merges from ``texts``.

        Args:
            texts: A string or an iterable of documents. Each document is
                pre-tokenized separately so no chunk spans two documents.
            vocab_size: Final vocabulary size, *including* the 256 byte tokens
                and the special tokens. For example, 4096 with one special
                token learns 4096 - 256 - 1 = 3839 merges.
            special_tokens: Strings that get reserved ids after the merges.
            verbose: Print progress every few hundred merges.
        """
        special_tokens = list(special_tokens)
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError(f"vocab_size={vocab_size} is too small (need >= {256 + len(special_tokens)})")
        if isinstance(texts, str):
            texts = [texts]

        # --- 1. Pre-tokenize and count unique chunks ---------------------
        # Training only needs how often each distinct chunk occurs, not the
        # order of chunks, so the corpus shrinks to a {chunk: count} table.
        chunk_counts: Counter[str] = Counter()
        for text in texts:
            chunk_counts.update(self._compiled_pattern.findall(text))
        if verbose:
            print(f"[bpe] {sum(chunk_counts.values()):,} chunks, {len(chunk_counts):,} unique")

        words: list[list[int]] = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        freqs: list[int] = list(chunk_counts.values())
        del chunk_counts

        # --- 2. Initial pair statistics ----------------------------------
        # pair_counts[p]   = weighted number of occurrences of pair p
        # pair_to_words[p] = indices of words that (may) contain p; this
        #                    lets a merge touch only the affected words.
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += f
                pair_to_words[pair].add(wi)

        # Lazy max-heap of (-count, pair). Instead of updating entries in
        # place (heapq can't), we push a new entry whenever a count changes
        # and skip stale entries when popping. Ties go to the smallest pair,
        # which keeps training deterministic.
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: dict[tuple[int, int], int] = {}
        vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

        for k in range(num_merges):
            # --- 3a. Pop the most frequent pair (skip stale entries) -----
            best = None
            while heap:
                neg_count, pair = heap[0]
                current = pair_counts.get(pair, 0)
                if current > 0 and current == -neg_count:
                    best = pair
                    break
                heapq.heappop(heap)
            if best is None:
                if verbose:
                    print(f"[bpe] no more pairs to merge after {k} merges")
                break

            new_id = 256 + k
            merges[best] = new_id
            vocab[new_id] = vocab[best[0]] + vocab[best[1]]

            # --- 3b. Apply the merge to affected words only --------------
            # For each affected word, remove the counts of all its pairs,
            # merge, and add back the counts of the new pairs. This is simpler
            # than special-casing neighbours and still costs O(len(word)).
            touched: set[tuple[int, int]] = set()
            for wi in pair_to_words.pop(best, ()):
                w = words[wi]
                f = freqs[wi]
                new_w = _merge_pair(w, best, new_id)
                if len(new_w) == len(w):
                    continue  # stale index entry: pair no longer in this word
                for pair in zip(w, w[1:]):
                    pair_counts[pair] -= f
                    touched.add(pair)
                for pair in zip(new_w, new_w[1:]):
                    pair_counts[pair] += f
                    pair_to_words[pair].add(wi)
                    touched.add(pair)
                words[wi] = new_w

            pair_counts.pop(best, None)
            for pair in touched:
                c = pair_counts.get(pair, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, pair))
                elif pair in pair_counts:
                    del pair_counts[pair]  # keep the dict small

            if verbose and (k + 1) % 500 == 0:
                print(f"[bpe] merge {k + 1}/{num_merges}: {vocab[new_id]!r} (count={-neg_count:,})")

        self.merges = merges
        self.vocab = vocab
        self._set_special_tokens(special_tokens)
        self._cache.clear()

    def _set_special_tokens(self, special_tokens: Iterable[str]) -> None:
        """Assign ids to special tokens right after the last merge id."""
        start = 256 + len(self.merges)
        self.special_tokens = {s: start + i for i, s in enumerate(special_tokens)}
        for s, i in self.special_tokens.items():
            self.vocab[i] = s.encode("utf-8")
        if self.special_tokens:
            # Longest first so one special token can't shadow another that
            # contains it.
            alternatives = sorted(self.special_tokens, key=len, reverse=True)
            self._special_pattern = re.compile("(" + "|".join(re.escape(s) for s in alternatives) + ")")
        else:
            self._special_pattern = None

    # ------------------------------------------------------------------ #
    # Encoding
    # ------------------------------------------------------------------ #
    def _bpe(self, chunk_bytes: bytes) -> list[int]:
        """Apply learned merges to a single chunk, lowest merge id first.

        The encoder must reproduce the training order: at each step, merge the
        adjacent pair whose merge was learned earliest (smallest new id).
        """
        ids = list(chunk_bytes)
        merges = self.merges
        while len(ids) >= 2:
            best_pair = None
            best_id = None
            for pair in zip(ids, ids[1:]):
                mid = merges.get(pair)
                if mid is not None and (best_id is None or mid < best_id):
                    best_id = mid
                    best_pair = pair
            if best_pair is None:
                break
            ids = _merge_pair(ids, best_pair, best_id)
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text and treat special-token strings as ordinary text."""
        out: list[int] = []
        cache = self._cache
        for chunk in self._compiled_pattern.findall(text):
            ids = cache.get(chunk)
            if ids is None:
                ids = self._bpe(chunk.encode("utf-8"))
                if len(cache) >= self._cache_max_size:
                    cache.clear()  # crude, but bounds memory on unusual corpora
                cache[chunk] = ids
            out.extend(ids)
        return out

    def encode(self, text: str, allowed_special: Union[str, set[str]] = "all") -> list[int]:
        """Encode text, mapping special-token strings to their reserved ids.

        Args:
            text: Input string.
            allowed_special: Which special tokens to recognise in ``text``:
                ``"all"`` (default), ``"none"`` (treat them as plain text,
                same as :meth:`encode_ordinary`), ``"none_raise"`` (raise if
                one appears, which catches accidental injection), or an
                explicit set of strings.
        """
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            for s in self.special_tokens:
                if s in text:
                    raise ValueError(f"special token {s!r} found in text but not allowed")
        elif isinstance(allowed_special, (set, frozenset)):
            special = {s: i for s, i in self.special_tokens.items() if s in allowed_special}
        else:
            raise ValueError(f"invalid allowed_special={allowed_special!r}")

        if not special:
            return self.encode_ordinary(text)

        alternatives = sorted(special, key=len, reverse=True)
        pattern = (
            self._special_pattern
            if len(special) == len(self.special_tokens)
            else re.compile("(" + "|".join(re.escape(s) for s in alternatives) + ")")
        )
        # With a capturing group, re.split keeps the separators, so the
        # special tokens show up as their own parts.
        out: list[int] = []
        for part in pattern.split(text):
            if not part:
                continue
            if part in special:
                out.append(special[part])
            else:
                out.extend(self.encode_ordinary(part))
        return out

    # ------------------------------------------------------------------ #
    # Decoding
    # ------------------------------------------------------------------ #
    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        """Concatenate the raw bytes of each token."""
        vocab = self.vocab
        return b"".join(vocab[int(i)] for i in ids)

    def decode(self, ids: Iterable[int]) -> str:
        """Decode ids to a string.

        A single token can end in the middle of a multi-byte UTF-8 character
        (e.g. when generation is cut off), so invalid sequences are replaced
        with U+FFFD instead of raising. Decoding a complete encoded string is
        always exact.
        """
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_str(self, token_id: int) -> str:
        """Human-readable form of one token, for inspection."""
        return self.vocab[token_id].decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: Union[str, Path]) -> None:
        """Save to a JSON file.

        Only the ordered merge list is needed: replaying it rebuilds ids and
        vocab. A readable vocab dump is added for inspection, but loading
        doesn't use it.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(self.merges.items(), key=lambda kv: kv[1])
        payload = {
            "format": FORMAT_VERSION,
            "pattern": self.pattern,
            "merges": [[a, b] for (a, b), _ in ordered],
            "special_tokens": self.special_tokens,
            "vocab_preview": {str(i): self.token_str(i) for i in range(self.vocab_size)},
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ByteBPETokenizer":
        """Load a tokenizer written by :meth:`save`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != FORMAT_VERSION:
            raise ValueError(f"unexpected tokenizer format: {payload.get('format')!r}")
        tok = cls(pattern=payload["pattern"])
        vocab = {i: bytes([i]) for i in range(256)}
        merges = {}
        for k, (a, b) in enumerate(payload["merges"]):
            new_id = 256 + k
            merges[(a, b)] = new_id
            vocab[new_id] = vocab[a] + vocab[b]
        tok.merges = merges
        tok.vocab = vocab
        # JSON keeps insertion order, so special ids come back in their
        # original order. Check that they match.
        specials = payload["special_tokens"]
        tok._set_special_tokens(sorted(specials, key=specials.get))
        if tok.special_tokens != specials:
            raise ValueError("special token ids in file are inconsistent with merge count")
        return tok
