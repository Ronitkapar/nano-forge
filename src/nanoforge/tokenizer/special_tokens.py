from __future__ import annotations

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end_turn|>",
    "<|reserved_0|>",
    "<|reserved_1|>",
)

EOT_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TURN_TOKEN = "<|end_turn|>"


def build_special_token_map(vocab_size: int = 16384) -> dict[str, int]:
    """Assign the 8 reserved special tokens to the top of the vocabulary."""
    if vocab_size < 256 + len(SPECIAL_TOKENS):
        raise ValueError(f"vocab_size must be >= {256 + len(SPECIAL_TOKENS)}, got {vocab_size}")
    base = vocab_size - len(SPECIAL_TOKENS)
    return {tok: base + idx for idx, tok in enumerate(SPECIAL_TOKENS)}
