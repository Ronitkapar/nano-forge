from __future__ import annotations

import contextlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cosine_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay from max_lr to min_lr."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def resolve_amp_context(
    dtype_name: str,
    device: torch.device,
) -> tuple[Any, torch.dtype, bool]:
    """Return (autocast_context, effective_dtype, use_grad_scaler)."""
    if device.type != "cuda":
        return contextlib.nullcontext(), torch.float32, False

    if dtype_name == "bfloat16":
        if torch.cuda.is_bf16_supported():
            return torch.amp.autocast("cuda", dtype=torch.bfloat16), torch.bfloat16, False
        print("[warn] bfloat16 requested but GPU does not support it; falling back to float16.")
        return torch.amp.autocast("cuda", dtype=torch.float16), torch.float16, True
    if dtype_name == "float16":
        return torch.amp.autocast("cuda", dtype=torch.float16), torch.float16, True
    return contextlib.nullcontext(), torch.float32, False


def estimate_mfu(
    non_emb_params: int,
    tokens_per_sec: float,
    device: torch.device,
) -> float:
    """Approximate Model FLOPs Utilization (6*N*tokens/sec / hardware_peak_flops)."""
    if device.type != "cuda" or tokens_per_sec <= 0:
        return 0.0
    gpu_name = torch.cuda.get_device_name(device).lower()
    if "a100" in gpu_name:
        peak_flops = 312e12
    elif "h100" in gpu_name:
        peak_flops = 989e12
    elif "l4" in gpu_name:
        peak_flops = 121e12
    elif "t4" in gpu_name:
        peak_flops = 65e12
    else:
        peak_flops = 150e12
    achieved_flops = 6.0 * float(non_emb_params) * tokens_per_sec
    return achieved_flops / peak_flops


def get_peak_vram_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024**3)


def save_checkpoint_atomic(payload: dict[str, Any], path: str | Path) -> Path:
    """Write checkpoint to a temporary file and atomically rename to prevent Drive corruption."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dest)
    return dest


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _to_cpu_byte_tensor(state: Any) -> torch.Tensor:
    if isinstance(state, torch.Tensor):
        return state.detach().to(device="cpu", dtype=torch.uint8)
    return torch.as_tensor(state, dtype=torch.uint8, device="cpu")


def restore_rng_state(state: dict[str, Any]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(_to_cpu_byte_tensor(state["torch"]))
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = state["cuda"]
        if isinstance(cuda_states, (list, tuple)):
            torch.cuda.set_rng_state_all([_to_cpu_byte_tensor(s) for s in cuda_states])
        else:
            torch.cuda.set_rng_state(_to_cpu_byte_tensor(cuda_states))


class JSONLLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()


def maybe_unassign_colab(enabled: bool) -> None:
    """Unassign Colab GPU runtime immediately after training finishes or errors."""
    if not enabled:
        return
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        print("[colab] Auto-unassigning runtime to protect compute units...")
        runtime.unassign()
    except ImportError:
        print("[colab] Not running inside Google Colab; skipping runtime.unassign().")
