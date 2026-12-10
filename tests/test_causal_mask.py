from __future__ import annotations

import torch

from nanoforge.config import ModelConfig
from nanoforge.model.transformer import NanoForgeLM


def test_future_token_perturbation_isolation() -> None:
    """Changing any token at position > t must produce zero change in logits at positions <= t."""
    torch.manual_seed(123)
    cfg = ModelConfig(
        vocab_size=128,
        max_seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        dropout=0.0,
    )
    model = NanoForgeLM(cfg)
    model.eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    cutoff = 7
    x2[:, cutoff + 1 :] = (x2[:, cutoff + 1 :] + 17) % cfg.vocab_size

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    assert torch.allclose(logits1[:, : cutoff + 1], logits2[:, : cutoff + 1], atol=1e-5)
    assert not torch.allclose(logits1[:, cutoff + 1 :], logits2[:, cutoff + 1 :], atol=1e-5)


def test_future_token_gradient_isolation() -> None:
    """Loss computed strictly at position t must have exact zero gradient wrt embeddings at pos > t."""
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=128,
        max_seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        dropout=0.0,
    )
    model = NanoForgeLM(cfg)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (1, 12))
    emb_holder: dict[str, torch.Tensor] = {}

    def _retain_hook(_module, _inp, out):
        out.retain_grad()
        emb_holder["emb"] = out

    handle = model.tok_emb.register_forward_hook(_retain_hook)
    try:
        logits, _ = model(x)
        target_pos = 5
        loss = logits[0, target_pos].sum()
        loss.backward()
        grad = emb_holder["emb"].grad
        assert grad is not None
        assert grad[0, : target_pos + 1].abs().sum().item() > 0.0
        assert grad[0, target_pos + 1 :].abs().max().item() == 0.0
    finally:
        handle.remove()
