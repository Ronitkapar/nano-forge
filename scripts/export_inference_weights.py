from __future__ import annotations

import argparse
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from nanoforge.config import ModelConfig
from nanoforge.model.rope import RotaryEmbedding
from nanoforge.model.transformer import NanoForgeLM
from nanoforge.train.utils import save_checkpoint_atomic

DTYPE_ALIASES: dict[str, str] = {
    "fp32": "float32",
    "float32": "float32",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "int8": "int8",
    "qint8": "int8",
    "dynamic_int8": "int8",
}

TORCH_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def normalize_dtype_name(dtype_name: str) -> str:
    key = dtype_name.strip().lower()
    if key not in DTYPE_ALIASES:
        raise ValueError(
            f"Unsupported dtype '{dtype_name}'. Expected one of: float32, bfloat16, float16, int8."
        )
    return DTYPE_ALIASES[key]


def clean_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip torch.compile '_orig_mod.' prefixes while preserving state_dict _metadata."""
    from collections import OrderedDict

    cleaned: OrderedDict[str, Any] = OrderedDict(
        (k.replace("_orig_mod.", ""), v) for k, v in state_dict.items()
    )
    meta = getattr(state_dict, "_metadata", None)
    if isinstance(meta, dict):
        cleaned._metadata = {k.replace("_orig_mod.", ""): v for k, v in meta.items()}
    return cleaned


def _replace_linear_with_qdyn(module: nn.Module) -> None:
    """Recursively replace nn.Linear layers with dynamic-quantized int8 Linear modules."""
    import torch.ao.nn.quantized.dynamic as qdyn

    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(
                module,
                name,
                qdyn.Linear(
                    child.in_features,
                    child.out_features,
                    bias_=(child.bias is not None),
                    dtype=torch.qint8,
                ),
            )
        else:
            _replace_linear_with_qdyn(child)


def export_inference_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path,
    dtype_name: str = "float16",
) -> dict[str, Any]:
    """Strip optimizer/training states and export a lean inference-only checkpoint."""
    norm_dtype = normalize_dtype_name(dtype_name)
    src = Path(checkpoint_path)
    dst = Path(output_path)

    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    raw_model_cfg = dict(ckpt["model_config"])
    model_cfg = ModelConfig(**raw_model_cfg)
    raw_sd = clean_state_dict(ckpt["model_state_dict"])

    kept = {"step", "tokens_seen", "best_val_loss", "run_name", "model_config", "model_state_dict"}
    stripped_keys = sorted(k for k in ckpt if k not in kept)

    if norm_dtype == "int8":
        model = NanoForgeLM(model_cfg)
        model.load_state_dict(raw_sd, strict=True)
        model.eval()
        del raw_sd
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", UserWarning)
            quantized = torch.ao.quantization.quantize_dynamic(
                model, {nn.Linear}, dtype=torch.qint8
            )
        exported_sd = quantized.state_dict()
        del model, quantized
        quantization = "dynamic_int8"
    else:
        target_dtype = TORCH_DTYPE_MAP[norm_dtype]
        exported_sd: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if model_cfg.tie_weights and k == "lm_head.weight" and "tok_emb.weight" in exported_sd:
                # Preserve shared storage so tied embeddings are not duplicated on disk or in RAM.
                exported_sd[k] = exported_sd["tok_emb.weight"]
            elif torch.is_floating_point(v):
                exported_sd[k] = v.detach().to(device="cpu", dtype=target_dtype).contiguous()
            else:
                exported_sd[k] = v.detach().cpu()
        if model_cfg.tie_weights and "tok_emb.weight" in exported_sd and "lm_head.weight" in exported_sd:
            exported_sd["lm_head.weight"] = exported_sd["tok_emb.weight"]
        del raw_sd
        quantization = None

    payload: dict[str, Any] = {
        "format": "nanoforge-infer-v1",
        "dtype": norm_dtype,
        "quantization": quantization,
        "run_name": ckpt.get("run_name"),
        "step": ckpt.get("step"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "model_config": asdict(model_cfg),
        "model_state_dict": exported_sd,
    }
    del ckpt

    save_checkpoint_atomic(payload, dst)
    src_bytes = src.stat().st_size
    dst_bytes = dst.stat().st_size
    return {
        "source": str(src),
        "output": str(dst),
        "dtype": norm_dtype,
        "quantization": quantization,
        "stripped_keys": stripped_keys,
        "source_bytes": src_bytes,
        "output_bytes": dst_bytes,
        "reduction_pct": round(100.0 * (1.0 - dst_bytes / max(src_bytes, 1)), 2),
    }


def load_inference_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    lean: bool = True,
    mmap: bool = False,
) -> tuple[NanoForgeLM, dict[str, Any]]:
    """Load an exported (or raw) checkpoint with minimal peak RAM using meta-device assignment."""
    ckpt = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        mmap=mmap,
    )
    model_cfg = ModelConfig(**ckpt["model_config"])
    sd = clean_state_dict(ckpt["model_state_dict"])
    quantization = ckpt.get("quantization")
    ckpt_dtype = ckpt.get("dtype")
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    del ckpt

    if lean:
        with torch.device("meta"):
            model = NanoForgeLM(model_cfg)
        if quantization == "dynamic_int8":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                _replace_linear_with_qdyn(model)
        model.load_state_dict(sd, strict=True, assign=True)
        if model_cfg.pos_encoding == "rope":
            model.rope = RotaryEmbedding(
                head_dim=model_cfg.head_dim,
                max_seq_len=model_cfg.max_seq_len,
                theta=model_cfg.rope_theta,
            )
        if model_cfg.tie_weights and quantization != "dynamic_int8":
            model.lm_head.weight = model.tok_emb.weight
    else:
        model = NanoForgeLM(model_cfg)
        if quantization == "dynamic_int8":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                _replace_linear_with_qdyn(model)
        model.load_state_dict(sd, strict=True)
        if ckpt_dtype in TORCH_DTYPE_MAP:
            model = model.to(dtype=TORCH_DTYPE_MAP[ckpt_dtype])

    del sd
    if str(device) != "cpu":
        model = model.to(device=device)
    model.eval()
    return model, meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strip training/optimizer state and export lean NanoForgeLM inference weights"
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Input .pt checkpoint path")
    parser.add_argument("--output", type=str, required=True, help="Output inference .pt path")
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float32", "fp32", "bfloat16", "bf16", "float16", "fp16", "int8", "qint8", "dynamic_int8"],
        help="Target inference weight dtype/quantization",
    )
    args = parser.parse_args()

    info = export_inference_checkpoint(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        dtype_name=args.dtype,
    )
    src_mb = info["source_bytes"] / (1024 * 1024)
    dst_mb = info["output_bytes"] / (1024 * 1024)
    print(
        f"[export] {info['source']} ({src_mb:.2f} MiB) -> {info['output']} ({dst_mb:.2f} MiB) | "
        f"dtype={info['dtype']} | quantization={info['quantization']} | "
        f"stripped={info['stripped_keys']} | size_reduction={info['reduction_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
