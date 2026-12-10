from __future__ import annotations

import torch

from nanoforge.config import ModelConfig
from nanoforge.model.transformer import NanoForgeLM


def _assert_kv_cache_equivalence(pos_encoding: str, n_kv_heads: int) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=256,
        max_seq_len=64,
        n_layers=3,
        d_model=96,
        n_heads=6,
        n_kv_heads=n_kv_heads,
        d_ff=256,
        pos_encoding=pos_encoding,  # type: ignore[arg-type]
        mlp_type="swiglu",
        dropout=0.0,
    )
    model = NanoForgeLM(cfg)
    model.eval()

    bsz, total_len = 2, 20
    prompt_len = 12
    tokens = torch.randint(0, cfg.vocab_size, (bsz, total_len))

    with torch.no_grad():
        full_logits, _ = model(tokens)

        cache = model.allocate_kv_cache(batch_size=bsz, max_seq_len=cfg.max_seq_len)
        prefill_logits, _ = model(tokens[:, :prompt_len], kv_cache=cache, start_pos=0)
        assert torch.allclose(prefill_logits, full_logits[:, :prompt_len], atol=1e-4, rtol=1e-4)

        step_logits = [prefill_logits]
        for pos in range(prompt_len, total_len):
            next_logit, _ = model(tokens[:, pos : pos + 1], kv_cache=cache, start_pos=pos)
            step_logits.append(next_logit)

        cached_logits = torch.cat(step_logits, dim=1)
        max_diff = (cached_logits - full_logits).abs().max().item()
        assert torch.allclose(cached_logits, full_logits, atol=1e-4, rtol=1e-4), (
            f"KV cache mismatch ({pos_encoding}, kv_heads={n_kv_heads}): max_diff={max_diff:.6e}"
        )


def test_kv_cache_rope_gqa() -> None:
    _assert_kv_cache_equivalence(pos_encoding="rope", n_kv_heads=2)


def test_kv_cache_rope_mha() -> None:
    _assert_kv_cache_equivalence(pos_encoding="rope", n_kv_heads=6)


def test_kv_cache_learned_pos_gqa() -> None:
    _assert_kv_cache_equivalence(pos_encoding="learned", n_kv_heads=2)
