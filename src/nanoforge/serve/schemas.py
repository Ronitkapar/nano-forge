from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Health check payload returned by GET /health."""

    status: Literal["ok", "loading", "error"]
    model_loaded: bool
    checkpoint: str | None = None
    dtype: str | None = None
    device: str = "cpu"
    rss_mb: float
    error: str | None = None


class ModelSpecs(BaseModel):
    """Model architecture specifications."""

    total_params: int
    total_params_human: str
    non_embedding_params: int
    embedding_params: int
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    gqa_ratio: str
    d_ff: int
    pos_encoding: str
    rope_theta: float
    mlp_type: str
    norm: str = "RMSNorm"
    max_seq_len: int
    vocab_size: int
    tie_weights: bool


class SFTPairCounts(BaseModel):
    train: int
    val: int


class SFTBenchmark(BaseModel):
    ast_valid_pct: float
    pass_at_1_pct: float
    pass_at_5_pct: float
    pass_at_1_or_5_pct: float
    val_loss: float
    val_ppl: float
    sft_response_val_loss: float
    sft_response_val_ppl: float


class BaseBenchmark(BaseModel):
    ast_valid_pct: float
    pass_at_1_pct: float
    pass_at_5_pct: float
    pass_at_1_or_5_pct: float
    val_loss: float
    val_ppl: float
    val_bpb: float


class KVCacheBenchmark(BaseModel):
    gqa_kv_reduction_pct: float
    b8_speedup: str
    b8_decode_tok_s: float


class BenchmarkHighlights(BaseModel):
    pretrain_tokens: str
    sft_pairs: SFTPairCounts
    sft_python: SFTBenchmark
    base_88m: BaseBenchmark
    kv_cache: KVCacheBenchmark


class InfoResponse(BaseModel):
    """Model card, specs, benchmarks, and active serving config returned by GET /api/info."""

    name: str
    model_loaded: bool
    active_checkpoint: str | None = None
    active_mode: Literal["sft", "raw"] = "sft"
    dtype: str | None = None
    device: str = "cpu"
    specs: ModelSpecs
    benchmarks: BenchmarkHighlights


class GenerateRequest(BaseModel):
    """Inference request payload for POST /api/generate and POST /api/generate/stream."""

    prompt: str = Field(..., min_length=1, max_length=8192)
    mode: Literal["sft", "raw"] = "sft"
    max_new_tokens: int = Field(default=160, ge=1, le=512)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_k: int = Field(default=50, ge=0, le=1000)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    system_prompt: str | None = Field(default=None, max_length=1024)

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must contain non-whitespace characters")
        return value


class GenerateResponse(BaseModel):
    """Generation output and telemetry returned by POST /api/generate."""

    generated_text: str
    full_text: str
    tokens_generated: int
    prompt_tokens: int
    elapsed_ms: float
    ttft_ms: float
    tok_per_sec: float
    stop_reason: str
    ast_valid: bool | None = None
    ast_error: str | None = None
