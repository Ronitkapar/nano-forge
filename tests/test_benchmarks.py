from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.eval_ppl_bpb import build_token_byte_lengths, evaluate_checkpoint_ppl_bpb
from benchmarks.eval_python import (
    _check_ast_valid,
    _execute_in_sandbox,
    _extract_candidate_code,
    _truncate_at_stop_tokens,
)
from benchmarks.plot_metrics import (
    plot_ablation_300m,
    plot_eval_base_vs_sft,
    plot_inference_profile,
    plot_pretrain_base,
    plot_sft_loss,
)
from benchmarks.profile_kv import run_profile
from nanoforge.config import ModelConfig
from nanoforge.model.generate import load_model_from_checkpoint
from nanoforge.model.transformer import NanoForgeLM
from nanoforge.tokenizer.bpe import ByteLevelBPE


def _make_tiny_tokenizer(vocab_size: int = 264) -> ByteLevelBPE:
    tok = ByteLevelBPE()
    tok.train(
        texts=["def add(a, b):\n    return a + b\n", "hello world 123\n"],
        vocab_size=vocab_size,
        reserve_special_tokens=True,
    )
    return tok


def _save_tiny_ckpt(path: Path, cfg: ModelConfig, orig_mod_prefix: bool = False) -> None:
    model = NanoForgeLM(cfg)
    state = model.state_dict()
    if orig_mod_prefix:
        state = {f"_orig_mod.{k}": v for k, v in state.items()}
    torch.save(
        {
            "step": 1,
            "model_config": {
                "vocab_size": cfg.vocab_size,
                "max_seq_len": cfg.max_seq_len,
                "n_layers": cfg.n_layers,
                "d_model": cfg.d_model,
                "n_heads": cfg.n_heads,
                "n_kv_heads": cfg.n_kv_heads,
                "d_ff": cfg.d_ff,
                "pos_encoding": cfg.pos_encoding,
                "mlp_type": cfg.mlp_type,
            },
            "model_state_dict": state,
        },
        path,
    )


def test_load_model_from_checkpoint_strips_orig_mod_and_dtype(tmp_path: Path) -> None:
    cfg = ModelConfig(
        vocab_size=264,
        max_seq_len=16,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
    )
    ckpt_path = tmp_path / "compiled.pt"
    _save_tiny_ckpt(ckpt_path, cfg, orig_mod_prefix=True)

    loaded = load_model_from_checkpoint(str(ckpt_path), device="cpu", dtype=torch.bfloat16)
    assert next(loaded.parameters()).dtype == torch.bfloat16
    assert loaded.count_parameters()["total"] == NanoForgeLM(cfg).count_parameters()["total"]


def test_eval_python_helpers_and_sandbox() -> None:
    assert _check_ast_valid("")[0] is False
    assert _check_ast_valid("   \n# just a comment\n")[0] is False
    assert _check_ast_valid("def f(:\n    pass")[0] is False
    assert _check_ast_valid("def f(x):\n    return x + 1")[0] is True

    fenced = "Here is the code:\n```python\ndef f(x):\n    return x\n```\nDone."
    assert _extract_candidate_code(fenced, "def f(x):", "sft") == "def f(x):\n    return x"

    base_comp = "    def helper(z):\n        return z + 1\n    return helper(x)\n\ndef next_fn():\n    pass"
    extracted = _extract_candidate_code(base_comp, "def f(x):", "base")
    assert "def helper(z):" in extracted
    assert "def next_fn():" not in extracted

    trunc_ids, reason = _truncate_at_stop_tokens(
        [10, 20, 99, 30], stop_ids=(99, 100), id_to_special={99: "<|end_turn|>"}
    )
    assert trunc_ids == [10, 20]
    assert reason == "<|end_turn|>"

    trunc_none, reason_none = _truncate_at_stop_tokens(
        [10, 20], stop_ids=(99,), id_to_special={99: "<|end_turn|>"}
    )
    assert trunc_none == [10, 20]
    assert reason_none == "max_new_tokens"

    assert _execute_in_sandbox("def f(x):\n    return x + 1", "assert f(2) == 3")[:2] == (True, "pass")
    assert _execute_in_sandbox("def f(x):\n    return x", "assert f(2) == 3")[:2] == (False, "wrong_logic")
    assert _execute_in_sandbox("def f(x):\n    return missing_var", "assert f(2) == 3")[:2] == (
        False,
        "runtime_error",
    )
    assert _execute_in_sandbox("def f(x):\n    while True:\n        pass", "f(1)", timeout_s=0.3)[:2] == (
        False,
        "timeout",
    )


def test_eval_ppl_bpb_and_rope_extrapolation(tmp_path: Path) -> None:
    tok = _make_tiny_tokenizer(vocab_size=264)
    byte_lens = build_token_byte_lengths(tok, tok.vocab_size)
    assert byte_lens[tok.token_to_id("<|endoftext|>")] == 0

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    tokens = np.full(100, tok.encode("abc")[0], dtype=np.uint16)
    tokens.tofile(shards_dir / "val_000.bin")

    rope_cfg = ModelConfig(
        vocab_size=264,
        max_seq_len=16,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        pos_encoding="rope",
    )
    learned_cfg = ModelConfig(
        vocab_size=264,
        max_seq_len=16,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        pos_encoding="learned",
    )
    rope_ckpt = tmp_path / "rope.pt"
    learned_ckpt = tmp_path / "learned.pt"
    _save_tiny_ckpt(rope_ckpt, rope_cfg)
    _save_tiny_ckpt(learned_ckpt, learned_cfg)

    rope_rows = evaluate_checkpoint_ppl_bpb(
        label="rope",
        checkpoint_path=str(rope_ckpt),
        data_dir=shards_dir,
        token_byte_lengths=byte_lens,
        seq_lengths=[16, 24],
        target_tokens=64,
        batch_size_1024=2,
        batch_size_extrap=2,
        device=torch.device("cpu"),
    )
    assert [r["status"] for r in rope_rows] == ["ok", "ok"]
    assert rope_rows[0]["val_bpb"] > 0
    assert "extrap_1024_end_ppl" in rope_rows[1]

    learned_rows = evaluate_checkpoint_ppl_bpb(
        label="learned",
        checkpoint_path=str(learned_ckpt),
        data_dir=shards_dir,
        token_byte_lengths=byte_lens,
        seq_lengths=[16, 24],
        target_tokens=64,
        batch_size_1024=2,
        batch_size_extrap=2,
        device=torch.device("cpu"),
    )
    assert learned_rows[0]["status"] == "ok"
    assert learned_rows[1]["status"] == "unsupported"


def test_profile_kv_smoke_and_ratio(tmp_path: Path) -> None:
    gqa_cfg = ModelConfig(
        vocab_size=128, max_seq_len=256, n_layers=2, d_model=48, n_heads=6, n_kv_heads=2, d_ff=96
    )
    mha_cfg = ModelConfig(
        vocab_size=128, max_seq_len=256, n_layers=2, d_model=48, n_heads=6, n_kv_heads=6, d_ff=96
    )
    gqa_ckpt = tmp_path / "gqa.pt"
    mha_ckpt = tmp_path / "mha.pt"
    _save_tiny_ckpt(gqa_ckpt, gqa_cfg)
    _save_tiny_ckpt(mha_ckpt, mha_cfg)

    report = run_profile(
        base_checkpoint=str(gqa_ckpt),
        mha_checkpoint=str(mha_ckpt),
        kv_prompt_lengths=[8],
        kv_gen_tokens=4,
        gqa_batch_size=8,
        gqa_prompt_len=64,
        gqa_gen_tokens=64,
        timed_runs=1,
        output_dir=tmp_path / "reports",
    )
    assert (tmp_path / "reports" / "profile_kv.json").exists()
    assert abs(report["gqa_vs_mha_summary"]["kv_cache_savings_ratio"] - 3.0) < 0.05


def test_plot_metrics_generates_all_five_charts(tmp_path: Path) -> None:
    base_m = tmp_path / "base.jsonl"
    lp_m = tmp_path / "lp.jsonl"
    mha_m = tmp_path / "mha.jsonl"
    sft_m = tmp_path / "sft.jsonl"

    pretrain_rows = [
        {"type": "train", "step": 1, "tokens_seen": 100_000_000, "train_loss": 4.2},
        {"type": "eval", "step": 2, "tokens_seen": 200_000_000, "val_loss": 3.5, "val_ppl": 33.1},
        {"type": "eval", "step": 3, "tokens_seen": 300_000_000, "val_loss": 3.2, "val_ppl": 24.5},
    ]
    for p in (base_m, lp_m, mha_m):
        p.write_text("\n".join(json.dumps(r) for r in pretrain_rows) + "\n", encoding="utf-8")

    sft_rows = [
        {"type": "eval", "epoch": 0.0, "step": 0, "val_loss": 2.0, "val_ppl": 7.39},
        {"type": "train", "epoch": 1.0, "step": 10, "train_loss": 1.1},
        {"type": "eval", "epoch": 2.0, "step": 20, "val_loss": 0.95, "val_ppl": 2.58},
    ]
    sft_m.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")

    prof_json = tmp_path / "profile_kv.json"
    prof_json.write_text(
        json.dumps(
            {
                "kv_cache_speedup_summary_b8": [
                    {
                        "prompt_len": 128,
                        "batch_size": 8,
                        "decode_on_tok_s": 500.0,
                        "decode_off_tok_s": 100.0,
                        "speedup_ratio": 5.0,
                    }
                ],
                "gqa_vs_mha": [
                    {
                        "config": "GQA-4",
                        "batch_size": 32,
                        "total_seq_len": 1024,
                        "analytical_kv_cache_mb": 192.0,
                        "decode_tok_s": 4000.0,
                    },
                    {
                        "config": "MHA-12",
                        "batch_size": 32,
                        "total_seq_len": 1024,
                        "analytical_kv_cache_mb": 576.0,
                        "decode_tok_s": 3000.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    eval_base = tmp_path / "eval_base.json"
    eval_sft = tmp_path / "eval_sft.json"
    for p, score in ((eval_base, 10.0), (eval_sft, 40.0)):
        p.write_text(
            json.dumps(
                {
                    "ast_valid_pct": score + 20.0,
                    "pass_at_1_pct": score,
                    "pass_at_5_pct": score + 10.0,
                    "failure_modes": {
                        "pass": 5,
                        "syntax_error": 10,
                        "wrong_logic": 25,
                        "runtime_error": 10,
                        "timeout": 0,
                    },
                }
            ),
            encoding="utf-8",
        )

    out_dir = tmp_path / "charts"
    out_dir.mkdir()
    paths = [
        plot_pretrain_base(base_m, out_dir),
        plot_ablation_300m(base_m, lp_m, mha_m, out_dir),
        plot_sft_loss(sft_m, out_dir),
        plot_inference_profile(prof_json, out_dir),
        plot_eval_base_vs_sft(eval_base, eval_sft, out_dir),
    ]
    for p in paths:
        assert p.exists() and p.stat().st_size > 1000
