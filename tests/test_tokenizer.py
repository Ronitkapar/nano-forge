from __future__ import annotations

from pathlib import Path

from nanoforge.tokenizer.bpe import ByteLevelBPE
from nanoforge.tokenizer.special_tokens import (
    ASSISTANT_TOKEN,
    END_TURN_TOKEN,
    EOT_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    SYSTEM_TOKEN,
    USER_TOKEN,
)

SAMPLE_CORPUS = [
    (
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        elif nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    )
    * 6,
    (
        "class Stack:\n"
        "    def __init__(self) -> None:\n"
        "        self._items = []\n"
        "    def push(self, item):\n"
        "        self._items.append(item)\n"
        "    def pop(self):\n"
        "        return self._items.pop()\n"
    )
    * 6,
]


def test_byte_level_bpe_roundtrip_and_edge_cases(tmp_path: Path) -> None:
    tok = ByteLevelBPE().train(SAMPLE_CORPUS, vocab_size=384)
    assert tok.vocab_size == 384
    assert len(tok.special_tokens) == len(SPECIAL_TOKENS)
    assert tok.token_to_id(EOT_TOKEN) == 384 - len(SPECIAL_TOKENS)

    edge_cases = [
        "def foo(x: int) -> int:\n    return x * 2\n",
        "    \t\tindented\r\nwindows\r\nnewlines",
        "Unicode & emojis: λx. x + π 🚀 日本語 café",
        r'regex_literal = r"^\d{2,4}\s+[A-Z]+$"',
        "f-string: f'value={12345}'",
        "",
    ]
    for s in edge_cases:
        ids = tok.encode(s, allowed_special="none")
        assert all(0 <= i < tok.vocab_size for i in ids)
        assert tok.decode(ids) == s

    tok.save(tmp_path / "tok")
    reloaded = ByteLevelBPE.load(tmp_path / "tok")
    for s in edge_cases:
        assert reloaded.encode(s, allowed_special="none") == tok.encode(s, allowed_special="none")


def test_special_token_isolation() -> None:
    tok = ByteLevelBPE().train(SAMPLE_CORPUS, vocab_size=320)
    chat = (
        f"{SYSTEM_TOKEN}You are concise.{END_TURN_TOKEN}\n"
        f"{USER_TOKEN}Reverse a string.{END_TURN_TOKEN}\n"
        f"{ASSISTANT_TOKEN}return s[::-1]{END_TURN_TOKEN}{EOT_TOKEN}"
    )
    ids = tok.encode(chat, allowed_special="all")
    assert ids[0] == tok.token_to_id(SYSTEM_TOKEN)
    assert ids[-1] == tok.token_to_id(EOT_TOKEN)
    assert tok.token_to_id(ASSISTANT_TOKEN) in ids
    assert tok.token_to_id(PAD_TOKEN) not in ids
    assert tok.decode(ids, skip_special_tokens=False) == chat

    ordinary_ids = tok.encode(EOT_TOKEN, allowed_special="none")
    assert tok.token_to_id(EOT_TOKEN) not in ordinary_ids
    assert tok.decode(ordinary_ids) == EOT_TOKEN
