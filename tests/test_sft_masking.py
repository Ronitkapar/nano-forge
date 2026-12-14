from __future__ import annotations

import contextlib
import json
from dataclasses import asdict
from functools import partial

import pytest
import torch
from torch.utils.data import DataLoader

from nanoforge.config import ModelConfig, SFTConfig, SFTExperimentConfig
from nanoforge.data.sft_dataset import (
    SFTDataset,
    SFTExample,
    build_sft_tokens_and_labels,
    collate_sft_batch,
    is_valid_python_output,
    prepare_sft_jsonl,
)
from nanoforge.model.generate import load_model_from_checkpoint
from nanoforge.model.transformer import NanoForgeLM
from nanoforge.tokenizer.bpe import ByteLevelBPE
from nanoforge.tokenizer.special_tokens import ASSISTANT_TOKEN, END_TURN_TOKEN, EOT_TOKEN, PAD_TOKEN
from nanoforge.train.sft import evaluate_sft, run_sft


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


def test_run_sft_orig_mod_loading_eval_schedule_and_checkpoints(tmp_path) -> None:
    corpus = [
        "def reverse_string(s: str) -> str:\n    return s[::-1]\n" * 4,
        "def is_prime(n: int) -> bool:\n    return n > 1\n" * 4,
        "def factorial(n: int) -> int:\n    return 1\n" * 4,
        "You are a concise Python coding assistant. Write a Python function.\n" * 4,
    ]
    tok_dir = tmp_path / "tokenizer"
    tok = ByteLevelBPE().train(corpus, vocab_size=320)
    tok.save(tok_dir)

    sft_dir = tmp_path / "sft_data"
    prepare_sft_jsonl(sft_dir, val_ratio=0.1, ast_filter=True, seed=42, synthetic=True)

    mcfg = ModelConfig(
        vocab_size=320,
        max_seq_len=256,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
    )
    base_model = NanoForgeLM(mcfg)
    orig_mod_state = {f"_orig_mod.{k}": v for k, v in base_model.state_dict().items()}
    base_ckpt_path = tmp_path / "base_step_006870.pt"
    torch.save(
        {
            "step": 6870,
            "model_config": asdict(mcfg),
            "model_state_dict": orig_mod_state,
            "optimizer_state_dict": {"stale": True},
        },
        base_ckpt_path,
    )

    out_dir = tmp_path / "sft_out"
    cfg = SFTExperimentConfig(
        run_name="test-sft",
        seed=42,
        sft=SFTConfig(
            base_checkpoint=str(base_ckpt_path),
            tokenizer_dir=str(tok_dir),
            sft_data_dir=str(sft_dir),
            output_dir=str(out_dir),
            dtype="float32",
            max_seq_len=256,
            batch_size=4,
            grad_accum_steps=2,
            epochs=2,
            warmup_ratio=0.1,
            max_lr=3e-5,
            min_lr=0.0,
            weight_decay=0.1,
            eval_fraction=0.5,
            log_interval=5,
            auto_unassign=False,
        ),
    )

    best_path = run_sft(cfg)
    assert best_path == out_dir / "best.pt"
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "final.pt").exists()
    assert (out_dir / "metrics.jsonl").exists()

    loaded_best = load_model_from_checkpoint(str(out_dir / "best.pt"), device="cpu")
    loaded_final = load_model_from_checkpoint(str(out_dir / "final.pt"), device="cpu")
    assert loaded_best.count_parameters()["total"] == base_model.count_parameters()["total"]
    assert loaded_final.count_parameters()["total"] == base_model.count_parameters()["total"]

    rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_rows = [r for r in rows if r["type"] == "eval"]
    assert eval_rows[0]["step"] == 0 and eval_rows[0]["epoch"] == 0.0
    epochs_logged = [r["epoch"] for r in eval_rows]
    assert 1.0 in epochs_logged
    assert 2.0 in epochs_logged
    for r in eval_rows:
        assert "val_loss" in r and "val_ppl" in r and "lr" in r and "peak_vram_gb" in r


def test_sft_nan_fail_fast(tmp_path) -> None:
    corpus = ["def f(x):\n    return x + 1\n" * 4]
    tok = ByteLevelBPE().train(corpus, vocab_size=320)
    sft_dir = tmp_path / "sft_data"
    prepare_sft_jsonl(sft_dir, val_ratio=0.1, ast_filter=True, seed=42, synthetic=True)
    val_ds = SFTDataset.from_jsonl(sft_dir / "val_sft.jsonl", tokenizer=tok, max_seq_len=256)
    val_loader = DataLoader(
        val_ds,
        batch_size=2,
        shuffle=False,
        collate_fn=partial(collate_sft_batch, pad_id=tok.token_to_id(PAD_TOKEN)),
    )

    mcfg = ModelConfig(
        vocab_size=320,
        max_seq_len=256,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
    )
    model = NanoForgeLM(mcfg)
    model.train()
    with torch.no_grad():
        model.tok_emb.weight.fill_(float("nan"))

    with pytest.raises(RuntimeError, match="Non-finite SFT validation loss"):
        evaluate_sft(model, val_loader, torch.device("cpu"), contextlib.nullcontext())
    assert model.training is True
