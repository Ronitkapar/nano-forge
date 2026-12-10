from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanoforge.config import ModelConfig


class SwiGLUMLP(nn.Module):
    """Bias-free SwiGLU feed-forward block: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class GELUMLP(nn.Module):
    """Standard bias-free GELU feed-forward block for optional SwiGLU vs GELU ablations."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.gelu(self.w_up(x), approximate="tanh")))
