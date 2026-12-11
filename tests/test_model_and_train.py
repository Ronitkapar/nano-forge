from __future__ import annotations

from pathlib import Path

import torch

from nanoforge.config import ModelConfig, load_experiment_config
from nanoforge.model.generate import GenerationConfig, generate_tokens
from nanoforge.model.transformer import NanoForgeLM
from nanoforge.train.utils import get_cosine_lr, get_rng_state, restore_rng_state


def test_base_88m_exact_parameter_count() -> None:
    cfg = load_experiment_config(Path(__file__).resolve().parents[1] / "configs" / "base_88m.yaml")
    model = NanoForgeLM(cfg.model)
    counts = model.count_parameters()
    assert counts["embeddings"] == 16384 * 768
    assert counts["total"] == 88_099_584
    assert counts["non_embedding"] == 75_516_672
    assert model.lm_head.weight is model.tok_emb.weight


def test_optimizer_weight_decay_groups() -> None:
    cfg = ModelConfig(
        vocab_size=256, max_seq_len=64, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128
    )
    model = NanoForgeLM(cfg)
    opt = model.configure_optimizers(lr=1e-3, weight_decay=0.1, device_type="cpu")
    assert len(opt.param_groups) == 2
    decay_group, nodecay_group = opt.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert nodecay_group["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay_group["params"])
    assert all(p.dim() < 2 for p in nodecay_group["params"])


def test_cosine_lr_schedule() -> None:
    assert abs(get_cosine_lr(0, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4) - 1e-4) < 1e-9
    assert abs(get_cosine_lr(9, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4) - 1e-3) < 1e-9
    assert abs(get_cosine_lr(100, warmup_steps=10, max_steps=100, max_lr=1e-3, min_lr=1e-4) - 1e-4) < 1e-9


def test_overfit_single_batch_and_generate() -> None:
    """Sanity check: a tiny model must rapidly drive loss near zero on a single fixed batch."""
    torch.manual_seed(7)
    cfg = ModelConfig(
        vocab_size=128, max_seq_len=32, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128
    )
    model = NanoForgeLM(cfg)
    opt = model.configure_optimizers(lr=5e-3, weight_decay=0.0, device_type="cpu")

    x = torch.randint(0, cfg.vocab_size, (4, 24))
    y = torch.roll(x, shifts=-1, dims=1)

    _, init_loss = model(x, targets=y)
    for _ in range(45):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    assert loss.item() < init_loss.item() * 0.25

    out, stats = generate_tokens(
        model,
        x[:1, :6],
        GenerationConfig(max_new_tokens=8, temperature=0.0, do_sample=False, use_cache=True),
    )
    assert out.shape == (1, 14)
    assert stats["tokens_generated"] == 8.0


def test_restore_rng_state_round_trip() -> None:
    state = get_rng_state()
    expected = torch.rand(4)
    state_copy = {
        "python": state["python"],
        "numpy": state["numpy"],
        "torch": state["torch"].to(torch.int64),
    }
    restore_rng_state(state_copy)
    assert torch.equal(torch.rand(4), expected)
