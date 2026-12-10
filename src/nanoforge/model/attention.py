from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanoforge.config import ModelConfig
from nanoforge.model.rope import apply_rotary_emb


class KVCache:
    """Preallocated per-layer KV cache for zero-reallocation autoregressive decoding."""

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        max_seq_len: int,
        n_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.k_cache = [
            torch.zeros((batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        self.v_cache = [
            torch.zeros((batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(n_layers)
        ]
        self.seq_len = 0

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_new = k.shape[2]
        end_pos = start_pos + t_new
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: end_pos={end_pos} exceeds max_seq_len={self.max_seq_len}"
            )
        self.k_cache[layer_idx][:, :, start_pos:end_pos, :] = k
        self.v_cache[layer_idx][:, :, start_pos:end_pos, :] = v
        if layer_idx == self.n_layers - 1:
            self.seq_len = end_pos
        return (
            self.k_cache[layer_idx][:, :, :end_pos, :],
            self.v_cache[layer_idx][:, :, :end_pos, :],
        )

    def reset(self) -> None:
        self.seq_len = 0

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k_cache) + sum(
            t.numel() * t.element_size() for t in self.v_cache
        )


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads from (B, n_kv_heads, T, head_dim) -> (B, n_heads, T, head_dim)."""
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
    )


class CausalSelfAttention(nn.Module):
    """Grouped-Query / Multi-Head Causal Self-Attention backed by PyTorch SDPA."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = config.n_rep
        self.dropout = config.dropout
        self.use_rope = config.pos_encoding == "rope"

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            if cos is None or sin is None:
                raise ValueError("RoPE cos/sin buffers must be provided when pos_encoding == 'rope'")
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v, start_pos=start_pos)

        k_exp = _repeat_kv(k, self.n_rep)
        v_exp = _repeat_kv(v, self.n_rep)

        t_q = q.shape[2]
        t_kv = k_exp.shape[2]
        drop_p = self.dropout if self.training else 0.0

        if attention_mask is None and start_pos == 0 and t_q == t_kv:
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=None, dropout_p=drop_p, is_causal=True
            )
        elif attention_mask is None and t_q == 1:
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=False
            )
        else:
            q_positions = torch.arange(start_pos, start_pos + t_q, device=x.device).unsqueeze(1)
            k_positions = torch.arange(t_kv, device=x.device).unsqueeze(0)
            causal = k_positions <= q_positions
            if attention_mask is not None:
                key_valid = attention_mask[:, None, None, :t_kv].bool()
                combined = causal[None, None, :, :] & key_valid
                no_valid = ~combined.any(dim=-1, keepdim=True)
                if no_valid.any():
                    combined = combined.clone()
                    combined[..., 0:1] = combined[..., 0:1] | no_valid
            else:
                combined = causal[None, None, :, :]
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=combined, dropout_p=drop_p, is_causal=False
            )

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.o_proj(y)
