from __future__ import annotations

import itertools
import json
import re
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Literal

import regex

from nanoforge.tokenizer.special_tokens import SPECIAL_TOKENS, build_special_token_map

PYTHON_BPE_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """Bijective GPT-2 byte-to-printable-unicode map (ensures 100% HF ByteLevel parity)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


@lru_cache(maxsize=1)
def unicode_to_bytes() -> dict[str, int]:
    return {v: k for k, v in bytes_to_unicode().items()}


def _get_pair_counts(word_freqs: dict[tuple[str, ...], int]) -> Counter[tuple[str, str]]:
    pairs: Counter[tuple[str, str]] = Counter()
    for symbols, freq in word_freqs.items():
        if len(symbols) < 2:
            continue
        for a, b in itertools.pairwise(symbols):
            pairs[(a, b)] += freq
    return pairs


def _merge_pair_in_vocab(
    pair: tuple[str, str],
    word_freqs: dict[tuple[str, ...], int],
) -> dict[tuple[str, ...], int]:
    a, b = pair
    merged_sym = a + b
    new_word_freqs: dict[tuple[str, ...], int] = {}
    for symbols, freq in word_freqs.items():
        if len(symbols) < 2:
            new_word_freqs[symbols] = freq
            continue
        out: list[str] = []
        i = 0
        n = len(symbols)
        while i < n:
            if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                out.append(merged_sym)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        new_word_freqs[tuple(out)] = freq
    return new_word_freqs


class ByteLevelBPE:
    """From-scratch byte-level BPE tokenizer with full HF vocab.json/merges.txt parity."""

    def __init__(
        self,
        vocab: dict[str, int] | None = None,
        merges: list[tuple[str, str]] | None = None,
        special_tokens: dict[str, int] | None = None,
        pattern: str = PYTHON_BPE_PATTERN,
    ) -> None:
        self.pattern = pattern
        self._compiled_pattern = regex.compile(pattern)
        self._byte_encoder = bytes_to_unicode()
        self._byte_decoder = unicode_to_bytes()

        self.vocab: dict[str, int] = dict(vocab) if vocab is not None else {}
        self.merges: list[tuple[str, str]] = list(merges) if merges is not None else []
        self.bpe_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self.special_tokens: dict[str, int] = dict(special_tokens) if special_tokens else {}
        self._rebuild_inverse_tables()
        self._chunk_cache: dict[str, list[int]] = {}

    def _rebuild_inverse_tables(self) -> None:
        self.id_to_token: dict[int, str] = {idx: tok for tok, idx in self.vocab.items()}
        self.id_to_special: dict[int, str] = {idx: tok for tok, idx in self.special_tokens.items()}
        for tok, idx in self.special_tokens.items():
            self.id_to_token[idx] = tok
        if self.special_tokens:
            escaped = sorted(
                (re.escape(tok) for tok in self.special_tokens),
                key=len,
                reverse=True,
            )
            self._special_regex = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._special_regex = None

    @property
    def vocab_size(self) -> int:
        if not self.id_to_token:
            return 0
        return max(self.id_to_token.keys()) + 1

    def token_to_id(self, token: str) -> int:
        if token in self.special_tokens:
            return self.special_tokens[token]
        return self.vocab[token]

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = 16384,
        reserve_special_tokens: bool = True,
    ) -> ByteLevelBPE:
        """Train byte-level BPE merges from scratch in pure Python."""
        special_map = build_special_token_map(vocab_size) if reserve_special_tokens else {}
        num_special = len(special_map)
        target_bpe_vocab = vocab_size - num_special
        if target_bpe_vocab < 256:
            raise ValueError(f"vocab_size too small for 256 bytes + {num_special} special tokens")

        vocab: dict[str, int] = {self._byte_encoder[b]: b for b in range(256)}
        merges: list[tuple[str, str]] = []

        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            if not text:
                continue
            for chunk in self._compiled_pattern.findall(text):
                encoded_chars = tuple(self._byte_encoder[b] for b in chunk.encode("utf-8"))
                word_freqs[encoded_chars] += 1

        word_freqs_dict = dict(word_freqs)
        num_merges = target_bpe_vocab - 256
        for _ in range(num_merges):
            pair_counts = _get_pair_counts(word_freqs_dict)
            if not pair_counts:
                break
            best_pair, best_freq = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if best_freq < 2:
                break
            merged_sym = best_pair[0] + best_pair[1]
            vocab[merged_sym] = len(vocab)
            merges.append(best_pair)
            word_freqs_dict = _merge_pair_in_vocab(best_pair, word_freqs_dict)

        self.vocab = vocab
        self.merges = merges
        self.bpe_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.special_tokens = special_map
        self._chunk_cache.clear()
        self._rebuild_inverse_tables()
        return self

    def _bpe_merge_symbols(self, symbols: list[str]) -> list[str]:
        if len(symbols) <= 1:
            return symbols
        while len(symbols) > 1:
            best_rank = float("inf")
            best_pair: tuple[str, str] | None = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_symbols: list[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return symbols

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self._compiled_pattern.findall(text):
            cached = self._chunk_cache.get(chunk)
            if cached is not None:
                ids.extend(cached)
                continue
            byte_syms = [self._byte_encoder[b] for b in chunk.encode("utf-8")]
            merged_syms = self._bpe_merge_symbols(byte_syms)
            chunk_ids = [self.vocab[sym] for sym in merged_syms]
            if len(self._chunk_cache) < 100_000:
                self._chunk_cache[chunk] = chunk_ids
            ids.extend(chunk_ids)
        return ids

    def encode(
        self,
        text: str,
        allowed_special: Literal["all", "none"] | set[str] = "all",
    ) -> list[int]:
        if not text:
            return []
        if allowed_special == "none" or self._special_regex is None:
            return self._encode_ordinary(text)

        if allowed_special == "all":
            active_special = set(self.special_tokens.keys())
        else:
            active_special = set(allowed_special)

        ids: list[int] = []
        for part in self._special_regex.split(text):
            if not part:
                continue
            if part in active_special:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        out_parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for idx in ids:
            idx_int = int(idx)
            if idx_int in self.id_to_special:
                flush_bytes()
                if not skip_special_tokens:
                    out_parts.append(self.id_to_special[idx_int])
                continue
            token_str = self.id_to_token.get(idx_int)
            if token_str is None:
                raise ValueError(f"Unknown token ID: {idx_int}")
            for ch in token_str:
                byte_buf.append(self._byte_decoder[ch])

        flush_bytes()
        return "".join(out_parts)

    def save(self, save_dir: str | Path) -> None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "vocab.json").write_text(
            json.dumps(self.vocab, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        merges_lines = ["#version: 0.2"] + [f"{a} {b}" for a, b in self.merges]
        (out_dir / "merges.txt").write_text("\n".join(merges_lines) + "\n", encoding="utf-8")
        meta = {
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
        }
        (out_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, load_dir: str | Path) -> ByteLevelBPE:
        d = Path(load_dir)
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        merges: list[tuple[str, str]] = []
        for line in (d / "merges.txt").read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#version"):
                continue
            a, b = line.split(" ")
            merges.append((a, b))

        meta_path = d / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pattern = meta.get("pattern", PYTHON_BPE_PATTERN)
            special_tokens = {k: int(v) for k, v in meta.get("special_tokens", {}).items()}
        else:
            pattern = PYTHON_BPE_PATTERN
            special_tokens = {}
            for tok in SPECIAL_TOKENS:
                if tok in vocab:
                    special_tokens[tok] = int(vocab.pop(tok))

        for tok in list(special_tokens.keys()):
            vocab.pop(tok, None)

        return cls(
            vocab={k: int(v) for k, v in vocab.items()},
            merges=merges,
            special_tokens=special_tokens,
            pattern=pattern,
        )


class FastBPETokenizer:
    """Thin wrapper around Hugging Face Rust `tokenizers.Tokenizer` for fast CPU sharding."""

    def __init__(self, tokenizer_json_path: str | Path, special_tokens: dict[str, int]) -> None:
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_json_path))
        self.special_tokens = dict(special_tokens)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def token_to_id(self, token: str) -> int:
        if token in self.special_tokens:
            return self.special_tokens[token]
        tid = self._tok.token_to_id(token)
        if tid is None:
            raise KeyError(f"Unknown token: {token}")
        return tid

    def encode(
        self,
        text: str,
        allowed_special: Literal["all", "none"] | set[str] = "all",
    ) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [enc.ids for enc in self._tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)


def load_tokenizer(
    tokenizer_dir: str | Path,
    prefer_fast: bool = True,
) -> ByteLevelBPE | FastBPETokenizer:
    """Load FastBPETokenizer (Rust) when tokenizer.json + `tokenizers` exist, else ByteLevelBPE."""
    d = Path(tokenizer_dir)
    tok_json = d / "tokenizer.json"
    meta_path = d / "meta.json"
    if prefer_fast and tok_json.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            special_tokens = {k: int(v) for k, v in meta.get("special_tokens", {}).items()}
            return FastBPETokenizer(tok_json, special_tokens)
        except ImportError:
            pass
    return ByteLevelBPE.load(d)
