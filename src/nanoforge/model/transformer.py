from __future__ import annotations

import inspect
import math

import torch
import torch.nn.functional as F
from torch import nn

from nanoforge.config import ModelConfig
from nanoforge.model.attention import CausalSelfAttention, KVCache
from nanoforge.model.mlp import GELUMLP, SwiGLUMLP
from nanoforge.model.rope import RotaryEmbedding


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with float32 variance stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class TransformerBlock(nn.Module):
    """Pre-norm Llama-style decoder block: RMSNorm -> GQA/MHA -> Residual -> RMSNorm -> MLP -> Residual."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config, layer_idx=layer_idx)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = SwiGLUMLP(config) if config.mlp_type == "swiglu" else GELUMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
            start_pos=start_pos,
        )
        x = x + self.mlp(self.mlp_norm(x))
        return x


class NanoForgeLM(nn.Module):
    """From-scratch decoder-only Transformer supporting RoPE/LearnedPos, GQA/MHA, SwiGLU/GELU, and KV-cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = (
            nn.Embedding(config.max_seq_len, config.d_model)
            if config.pos_encoding == "learned"
            else None
        )
        self.rope = (
            RotaryEmbedding(
                head_dim=config.head_dim,
                max_seq_len=config.max_seq_len,
                theta=config.rope_theta,
            )
            if config.pos_encoding == "rope"
            else None
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2.0 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=residual_std)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> dict[str, int]:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        emb_params = self.tok_emb.weight.numel()
        if self.pos_emb is not None:
            emb_params += self.pos_emb.weight.numel()
        return {
            "total": total,
            "embeddings": emb_params,
            "non_embedding": total - emb_params,
        }

    def allocate_kv_cache(
        self,
        batch_size: int,
        max_seq_len: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> KVCache:
        param = next(self.parameters())
        return KVCache(
            n_layers=self.config.n_layers,
            batch_size=batch_size,
            max_seq_len=max_seq_len or self.config.max_seq_len,
            n_kv_heads=self.config.n_kv_heads,
            head_dim=self.config.head_dim,
            device=device or param.device,
            dtype=dtype or param.dtype,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _bsz, seq_len = input_ids.shape
        x = self.tok_emb(input_ids)

        cos = sin = None
        if self.pos_emb is not None:
            if start_pos + seq_len > self.config.max_seq_len:
                raise ValueError(
                    f"Sequence length {start_pos + seq_len} exceeds learned pos_emb limit "
                    f"({self.config.max_seq_len})"
                )
            positions = torch.arange(start_pos, start_pos + seq_len, device=input_ids.device)
            x = x + self.pos_emb(positions).unsqueeze(0)
        elif self.rope is not None:
            cos, sin = self.rope.get_cos_sin(seq_len=seq_len, start_pos=start_pos, device=x.device)

        for block in self.blocks:
            x = block(
                x,
                cos=cos,
                sin=sin,
                attention_mask=attention_mask,
                kv_cache=kv_cache,
                start_pos=start_pos,
            )

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    def configure_optimizers(
        self,
        lr: float,
        weight_decay: float,
        betas: tuple[float, float] = (0.9, 0.95),
        device_type: str = "cuda",
    ) -> torch.optim.AdamW:
        decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = []
        seen: set[int] = set()
        for p in self.parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.dim() >= 2:
                decay_params.append(p)
            else:
                nodecay_params.append(p)

        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        fused_supported = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_supported and device_type == "cuda"
        return torch.optim.AdamW(param_groups, lr=lr, betas=betas, fused=use_fused)
