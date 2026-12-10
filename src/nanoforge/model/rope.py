from __future__ import annotations

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE) with precomputed cos/sin cache up to 2x max_seq_len."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 1024,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self.register_buffer("_cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len * 2)

    def _build_cache(self, seq_len: int) -> None:
        device = self.inv_freq.device
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        self._cos_cached = torch.cos(freqs)
        self._sin_cached = torch.sin(freqs)
        self._cached_len = seq_len

    def get_cos_sin(
        self,
        seq_len: int,
        start_pos: int = 0,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = start_pos + seq_len
        if needed > self._cached_len or (device is not None and self._cos_cached.device != device):
            if device is not None and self.inv_freq.device != device:
                self.inv_freq = self.inv_freq.to(device)
            self._build_cache(max(needed, self._cached_len * 2 if self._cached_len else needed))
        cos = self._cos_cached[start_pos : start_pos + seq_len]
        sin = self._sin_cached[start_pos : start_pos + seq_len]
        return cos, sin


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to query/key tensor of shape (B, n_heads, T, head_dim)."""
    orig_dtype = x.dtype
    x_fp32 = x.float()
    half = x_fp32.shape[-1] // 2
    x1 = x_fp32[..., :half]
    x2 = x_fp32[..., half:]
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    out = torch.cat((x1 * cos_b - x2 * sin_b, x2 * cos_b + x1 * sin_b), dim=-1)
    return out.to(orig_dtype)
