from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

try:
    import yaml
except ImportError:  # pragma: no cover - lightweight fallback when PyYAML is absent
    yaml = None


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    max_seq_len: int = 1024
    n_layers: int = 12
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    d_ff: int = 2048
    pos_encoding: Literal["rope", "learned"] = "rope"
    rope_theta: float = 10000.0
    mlp_type: Literal["swiglu", "gelu"] = "swiglu"
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.pos_encoding not in ("rope", "learned"):
            raise ValueError(f"Unsupported pos_encoding: {self.pos_encoding}")
        if self.mlp_type not in ("swiglu", "gelu"):
            raise ValueError(f"Unsupported mlp_type: {self.mlp_type}")
        if self.vocab_size > 65535:
            raise ValueError("vocab_size exceeds uint16 range (65535)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_rep(self) -> int:
        return self.n_heads // self.n_kv_heads


@dataclass
class TrainConfig:
    data_dir: str = "/content/shards"
    tokenizer_dir: str = "artifacts/tokenizer"
    output_dir: str = "runs/base_88m"
    local_checkpoint_dir: str = "checkpoints/base_88m"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    torch_compile: bool = True
    batch_size: int = 32
    grad_accum_steps: int = 8
    max_steps: int = 6870
    stop_at_step: int | None = None
    warmup_steps: int = 350
    max_lr: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_interval: int = 25
    eval_interval: int = 250
    eval_batches: int = 200
    checkpoint_interval: int = 500
    milestone_steps: list[int] = field(default_factory=lambda: [1145, 3435, 6870])
    num_workers: int = 2
    auto_unassign: bool = False

    @property
    def effective_stop_step(self) -> int:
        return self.stop_at_step if self.stop_at_step is not None else self.max_steps


@dataclass
class SFTConfig:
    base_checkpoint: str = "runs/base_88m/latest.pt"
    tokenizer_dir: str = "artifacts/tokenizer"
    sft_data_dir: str = "artifacts/sft_data"
    output_dir: str = "runs/sft_python"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    torch_compile: bool = False
    max_seq_len: int = 1024
    batch_size: int = 8
    grad_accum_steps: int = 4
    epochs: int = 2
    warmup_ratio: float = 0.1
    max_lr: float = 3e-5
    min_lr: float = 0.0
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_fraction: float = 0.25
    val_ratio: float = 0.05
    log_interval: int = 10
    ast_filter: bool = True
    system_prompt: str = "You are a concise Python coding assistant."
    auto_unassign: bool = False


@dataclass
class ExperimentConfig:
    run_name: str = "nano-forge-88m-base"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SFTExperimentConfig:
    run_name: str = "nano-forge-88m-sft-python"
    seed: int = 42
    sft: SFTConfig = field(default_factory=SFTConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fallback_parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("null", "None", "~"):
        return None
    if val in ("true", "True"):
        return True
    if val in ("false", "False"):
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        return ast.literal_eval(val)
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _load_yaml_raw(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}

    root: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = _strip_inline_comment(raw_line).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, value = line.strip().partition(":")
        key = key.strip()
        value = value.strip()
        if indent == 0:
            if value == "":
                root[key] = {}
                current_section = root[key]
            else:
                root[key] = _fallback_parse_scalar(value)
                current_section = None
        elif current_section is not None:
            current_section[key] = _fallback_parse_scalar(value)
    return root


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = _load_yaml_raw(path)
    model_cfg = ModelConfig(**raw.get("model", {}))
    train_cfg = TrainConfig(**raw.get("train", {}))
    return ExperimentConfig(
        run_name=raw.get("run_name", "nano-forge"),
        seed=int(raw.get("seed", 42)),
        model=model_cfg,
        train=train_cfg,
    )


def load_sft_config(path: str | Path) -> SFTExperimentConfig:
    raw = _load_yaml_raw(path)
    sft_cfg = SFTConfig(**raw.get("sft", {}))
    return SFTExperimentConfig(
        run_name=raw.get("run_name", "nano-forge-sft"),
        seed=int(raw.get("seed", 42)),
        sft=sft_cfg,
    )
