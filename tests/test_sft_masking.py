from __future__ import annotations

from nanoforge.data.sft_dataset import (
    SFTExample,
    build_sft_tokens_and_labels,
    collate_sft_batch,
    is_valid_python_output,
)
from nanoforge.tokenizer.bpe import ByteLevelBPE
from nanoforge.tokenizer.special_tokens import ASSISTANT_TOKEN, END_TURN_TOKEN, EOT_TOKEN, PAD_TOKEN


def test_sft_loss_masking_and_dynamic_padding() -> None:
    corpus = [
        "def reverse_string(s: str) -> str:\n    return s[::-1]\n" * 4,
        "You are a concise Python coding assistant. Write a Python function.\n" * 4,
    ]
    tok = ByteLevelBPE().train(corpus, vocab_size=320)

    ex1 = SFTExample(
        instruction="Write a function to reverse a string.",
        input_text="",
        output="def reverse_string(s):\n    return s[::-1]",
    )
    ex2 = SFTExample(
        instruction="Add two numbers.",
        input_text="a, b",
        output="def add(a, b):\n    return a + b",
    )

    item1 = build_sft_tokens_and_labels(ex1, tok, max_seq_len=256)
    item2 = build_sft_tokens_and_labels(ex2, tok, max_seq_len=256)
    assert item1 is not None and item2 is not None
    ids1, labels1 = item1
    ids2, labels2 = item2

    assistant_id = tok.token_to_id(ASSISTANT_TOKEN)
    end_turn_id = tok.token_to_id(END_TURN_TOKEN)
    eot_id = tok.token_to_id(EOT_TOKEN)
    pad_id = tok.token_to_id(PAD_TOKEN)

    asst_idx = ids1.index(assistant_id)
    assert all(lbl == -100 for lbl in labels1[: asst_idx + 1])
    assert all(lbl != -100 for lbl in labels1[asst_idx + 1 :])
    assert labels1[-2] == end_turn_id
    assert labels1[-1] == eot_id

    batch = collate_sft_batch([(ids1, labels1), (ids2, labels2)], pad_id=pad_id)
    seq_len = batch["input_ids"].shape[1]
    assert batch["input_ids"].shape == batch["targets"].shape == batch["attention_mask"].shape

    for row_idx, raw_ids in enumerate((ids1, ids2)):
        valid_input_len = min(len(raw_ids), seq_len)
        valid_target_len = len(raw_ids) - 1
        assert batch["attention_mask"][row_idx, :valid_input_len].eq(1).all()
        if valid_input_len < seq_len:
            assert batch["attention_mask"][row_idx, valid_input_len:].eq(0).all()
        if valid_target_len < seq_len:
            assert batch["targets"][row_idx, valid_target_len:].eq(-100).all()


def test_ast_python_filter() -> None:
    assert is_valid_python_output("```python\ndef f(x):\n    return x + 1\n```")
    assert not is_valid_python_output("```python\ndef f(x)\n    return x + 1\n```")
    assert is_valid_python_output("def ok(a, b):\n    return a * b")
    assert not is_valid_python_output("def broken(a, b:\n    return a * b")
