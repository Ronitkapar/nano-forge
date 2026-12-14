from __future__ import annotations

import ast
import gc
import logging
import os
import resource
import threading
import time
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from nanoforge.config import ModelConfig
from nanoforge.data.sft_dataset import extract_python_blocks, format_sft_prompt
from nanoforge.model.generate import sample_next_token
from nanoforge.model.rope import RotaryEmbedding
from nanoforge.model.transformer import NanoForgeLM
from nanoforge.serve.schemas import (
    BaseBenchmark,
    BenchmarkHighlights,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    InfoResponse,
    KVCacheBenchmark,
    ModelSpecs,
    SFTBenchmark,
    SFTPairCounts,
)
from nanoforge.tokenizer import ByteLevelBPE, load_tokenizer
from nanoforge.tokenizer.special_tokens import END_TURN_TOKEN, EOT_TOKEN

logger = logging.getLogger(__name__)

_PYTHON_CODE_CUES = ("def ", "class ", "import ", "from ", "return ", "for ", "while ", "if ", "=")

_DEFAULT_88M_SPECS = ModelSpecs(
    total_params=88_099_584,
    total_params_human="88.1M",
    non_embedding_params=75_516_672,
    embedding_params=12_582_912,
    n_layers=12,
    d_model=768,
    n_heads=12,
    n_kv_heads=4,
    gqa_ratio="3:1",
    d_ff=2048,
    pos_encoding="rope",
    rope_theta=10000.0,
    mlp_type="swiglu",
    norm="RMSNorm",
    max_seq_len=1024,
    vocab_size=16384,
    tie_weights=True,
)

_BENCHMARKS = BenchmarkHighlights(
    pretrain_tokens="1.80B",
    sft_pairs=SFTPairCounts(train=16414, val=866),
    sft_python=SFTBenchmark(
        ast_valid_pct=94.0,
        pass_at_1_pct=12.0,
        pass_at_5_pct=10.0,
        pass_at_1_or_5_pct=16.0,
        val_loss=1.9486,
        val_ppl=7.02,
        sft_response_val_loss=0.9438,
        sft_response_val_ppl=2.57,
    ),
    base_88m=BaseBenchmark(
        ast_valid_pct=84.0,
        pass_at_1_pct=2.0,
        pass_at_5_pct=6.0,
        pass_at_1_or_5_pct=6.0,
        val_loss=1.8541,
        val_ppl=6.39,
        val_bpb=0.7068,
    ),
    kv_cache=KVCacheBenchmark(
        gqa_kv_reduction_pct=66.7,
        b8_speedup="1.50x",
        b8_decode_tok_s=578.2,
    ),
)


@dataclass
class ServeSettings:
    """Configuration for model serving, resolved from environment variables by default."""

    checkpoint_path: str = "artifacts/weights/sft_python_infer.pt"
    weights_url: str | None = None
    tokenizer_dir: str = "artifacts/tokenizer"
    dtype: str = "auto"
    device: str = "cpu"
    default_mode: Literal["sft", "raw"] = "sft"
    system_prompt: str = "You are a concise Python coding assistant."
    cpu_threads: int | None = 2
    preload: bool = True

    @classmethod
    def from_env(cls) -> ServeSettings:
        mode_raw = os.getenv("NANOFORGE_DEFAULT_MODE", "sft").strip().lower()
        default_mode: Literal["sft", "raw"] = "raw" if mode_raw == "raw" else "sft"
        threads_raw = os.getenv("NANOFORGE_CPU_THREADS", "2").strip()
        cpu_threads = int(threads_raw) if threads_raw and int(threads_raw) > 0 else None
        preload_raw = os.getenv("NANOFORGE_PRELOAD", "true").strip().lower()
        return cls(
            checkpoint_path=os.getenv(
                "NANOFORGE_CHECKPOINT", "artifacts/weights/sft_python_infer.pt"
            ),
            weights_url=os.getenv("NANOFORGE_WEIGHTS_URL") or None,
            tokenizer_dir=os.getenv("NANOFORGE_TOKENIZER_DIR", "artifacts/tokenizer"),
            dtype=os.getenv("NANOFORGE_DTYPE", "auto").strip().lower(),
            device=os.getenv("NANOFORGE_DEVICE", "cpu").strip().lower(),
            default_mode=default_mode,
            system_prompt=os.getenv(
                "NANOFORGE_SYSTEM_PROMPT", "You are a concise Python coding assistant."
            ),
            cpu_threads=cpu_threads,
            preload=preload_raw not in ("0", "false", "no"),
        )


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    try:
        import psutil

        rss_bytes = psutil.Process(os.getpid()).memory_info().rss
        return round(rss_bytes / (1024.0 * 1024.0), 2)
    except (ImportError, OSError) as exc:
        logger.debug("psutil RSS lookup unavailable, using /proc/self/status fallback: %s", exc)

    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / 1024.0, 2)

    max_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(max_rss_kb / 1024.0, 2)


def _format_param_human(n_params: int) -> str:
    if n_params >= 1_000_000:
        return f"{n_params / 1_000_000:.1f}M"
    if n_params >= 1_000:
        return f"{n_params / 1_000:.1f}K"
    return str(n_params)


def _format_syntax_error(exc: SyntaxError) -> str:
    loc = f" (line {exc.lineno})" if exc.lineno else ""
    return f"{type(exc).__name__}: {exc.msg}{loc}"


def validate_python_ast(
    generated_text: str,
    prompt: str = "",
    mode: Literal["sft", "raw"] = "sft",
) -> tuple[bool | None, str | None]:
    """Validate Python syntax of generated code blocks or raw completion output."""
    text = generated_text.strip()
    if not text:
        return False, "Empty output"

    blocks = extract_python_blocks(text)
    if blocks:
        for block in blocks:
            try:
                tree = ast.parse(block)
            except SyntaxError as exc:
                return False, _format_syntax_error(exc)
            if not tree.body:
                return False, "Empty code block"
        return True, None

    try:
        tree = ast.parse(text)
        if tree.body:
            return True, None
    except SyntaxError as exc:
        if mode == "raw" and prompt.strip():
            combined = f"{prompt}{generated_text}"
            try:
                combined_tree = ast.parse(combined)
                if combined_tree.body:
                    return True, None
            except SyntaxError as combined_exc:
                if any(cue in combined for cue in _PYTHON_CODE_CUES):
                    return False, _format_syntax_error(combined_exc)
                return None, None
        if any(cue in text for cue in _PYTHON_CODE_CUES):
            return False, _format_syntax_error(exc)
        return None, None

    return None, None


def _download_weights(url: str, dest: Path) -> None:
    """Download checkpoint atomically from URL to dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.part")
    logger.info("Downloading weights from %s to %s", url, dest)
    req = urllib.request.Request(url, headers={"User-Agent": "nano-forge-serve/0.1"})
    bytes_written = 0
    next_log_mb = 25
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as fh:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                bytes_written += len(chunk)
                mb = bytes_written / (1024 * 1024)
                if mb >= next_log_mb:
                    logger.info("Downloaded %.1f MB...", mb)
                    next_log_mb += 25
        if bytes_written == 0:
            raise RuntimeError(f"Downloaded 0 bytes from {url}")
        os.replace(tmp_path, dest)
        logger.info("Saved downloaded checkpoint (%.1f MB) to %s", bytes_written / 1048576, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _torch_load_lean(path: Path) -> dict[str, Any]:
    """Load checkpoint onto CPU using mmap when supported to avoid extra memory spikes."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except (TypeError, RuntimeError):
        return torch.load(path, map_location="cpu", weights_only=False)


def _clean_state_dict(raw_state: dict[str, Any]) -> OrderedDict[str, Any]:
    """Strip _orig_mod. prefixes while preserving state_dict _metadata for quantized layers."""
    cleaned: OrderedDict[str, Any] = OrderedDict(
        (k.replace("_orig_mod.", ""), v) for k, v in raw_state.items()
    )
    meta = getattr(raw_state, "_metadata", None)
    if isinstance(meta, dict):
        cleaned._metadata = {k.replace("_orig_mod.", ""): v for k, v in meta.items()}
    return cleaned


def _replace_linear_with_qdyn(module: torch.nn.Module) -> None:
    """Recursively replace nn.Linear layers with dynamic-quantized int8 Linear modules."""
    import torch.ao.nn.quantized.dynamic as qdyn

    for name, child in module.named_children():
        if isinstance(child, torch.nn.Linear):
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


def _resolve_target_dtype(requested: str, ckpt_dtype: str | None, ckpt_quant: str | None) -> str:
    if requested != "auto":
        if requested in ("fp32", "float32"):
            return "float32"
        if requested in ("bf16", "bfloat16"):
            return "bfloat16"
        if requested in ("fp16", "float16"):
            return "float16"
        if requested in ("int8", "qint8", "dynamic_int8"):
            return "int8"
        raise ValueError(f"Unsupported NANOFORGE_DTYPE={requested!r}")

    if ckpt_quant in ("int8", "qint8", "dynamic_int8"):
        return "int8"
    if ckpt_dtype in ("bfloat16", "torch.bfloat16"):
        return "bfloat16"
    if ckpt_dtype in ("float16", "torch.float16"):
        return "float16"
    return "float32"


class InferenceEngine:
    """Thread-safe CPU/GPU inference engine for NanoForgeLM."""

    def __init__(self, settings: ServeSettings | None = None) -> None:
        self.settings = settings or ServeSettings.from_env()
        self._gen_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self.model: NanoForgeLM | None = None
        self.tokenizer: ByteLevelBPE | None = None
        self.model_config: ModelConfig | None = None
        self.param_counts: dict[str, int] | None = None
        self.active_dtype: str | None = None
        self.active_device: str = self.settings.device
        self.status: Literal["loading", "ok", "error"] = "loading"
        self.error: str | None = None
        self._stop_ids: tuple[int, ...] = ()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None and self.status == "ok"

    def load(self) -> None:
        """Load tokenizer and model checkpoint into memory."""
        with self._load_lock:
            self.status = "loading"
            self.error = None
            try:
                if self.settings.cpu_threads and self.settings.cpu_threads > 0:
                    torch.set_num_threads(self.settings.cpu_threads)

                tok_dir = Path(self.settings.tokenizer_dir)
                if not tok_dir.exists():
                    raise FileNotFoundError(f"Tokenizer directory not found: {tok_dir}")
                tokenizer = load_tokenizer(tok_dir, prefer_fast=False)

                ckpt_path = Path(self.settings.checkpoint_path)
                if not ckpt_path.exists():
                    if self.settings.weights_url:
                        _download_weights(self.settings.weights_url, ckpt_path)
                    else:
                        raise FileNotFoundError(
                            f"Checkpoint not found at {ckpt_path} and NANOFORGE_WEIGHTS_URL is unset"
                        )

                ckpt = _torch_load_lean(ckpt_path)
                if "model_config" not in ckpt or "model_state_dict" not in ckpt:
                    raise ValueError(
                        f"Invalid checkpoint format at {ckpt_path}: expected model_config and model_state_dict"
                    )

                model_cfg = ModelConfig(**ckpt["model_config"])
                ckpt_dtype = str(ckpt.get("dtype")) if ckpt.get("dtype") is not None else None
                ckpt_quant = (
                    str(ckpt.get("quantization"))
                    if ckpt.get("quantization") is not None
                    else None
                )
                raw_state = ckpt.pop("model_state_dict")
                del ckpt
                gc.collect()

                cleaned = _clean_state_dict(raw_state)
                del raw_state

                if (
                    ckpt_quant not in ("int8", "qint8", "dynamic_int8")
                    and model_cfg.tie_weights
                    and "lm_head.weight" not in cleaned
                    and "tok_emb.weight" in cleaned
                ):
                    cleaned["lm_head.weight"] = cleaned["tok_emb.weight"]

                target_dtype = _resolve_target_dtype(self.settings.dtype, ckpt_dtype, ckpt_quant)
                device = torch.device(self.settings.device)

                if ckpt_quant in ("int8", "qint8", "dynamic_int8"):
                    with torch.device("meta"):
                        model = NanoForgeLM(model_cfg)
                    _replace_linear_with_qdyn(model)
                    model.load_state_dict(cleaned, strict=True, assign=True)
                    del cleaned
                    if model.rope is not None:
                        model.rope = RotaryEmbedding(
                            head_dim=model_cfg.head_dim,
                            max_seq_len=model_cfg.max_seq_len,
                            theta=model_cfg.rope_theta,
                        )
                    model.eval()
                    device = torch.device("cpu")
                    gc.collect()
                    param_counts = self._count_model_params(model_cfg, model)
                else:
                    # Build on meta device then assign weights to avoid double weight allocation in RAM.
                    with torch.device("meta"):
                        model = NanoForgeLM(model_cfg)
                    model.load_state_dict(cleaned, strict=True, assign=True)
                    del cleaned
                    if model_cfg.tie_weights:
                        model.lm_head.weight = model.tok_emb.weight
                    if model.rope is not None:
                        model.rope = RotaryEmbedding(
                            head_dim=model_cfg.head_dim,
                            max_seq_len=model_cfg.max_seq_len,
                            theta=model_cfg.rope_theta,
                        )
                    param_counts = model.count_parameters()
                    model.eval()

                    if target_dtype == "bfloat16":
                        model = model.to(device=device, dtype=torch.bfloat16)
                    elif target_dtype == "float16":
                        model = model.to(device=device, dtype=torch.float16)
                    elif target_dtype == "int8":
                        model = model.to(device="cpu", dtype=torch.float32)
                        model = torch.ao.quantization.quantize_dynamic(
                            model, {torch.nn.Linear}, dtype=torch.qint8
                        )
                        device = torch.device("cpu")
                    else:
                        model = model.to(device=device, dtype=torch.float32)
                    gc.collect()

                stop_ids = tuple(
                    tokenizer.token_to_id(t)
                    for t in (EOT_TOKEN, END_TURN_TOKEN)
                    if t in tokenizer.special_tokens
                )

                self.model = model
                self.tokenizer = tokenizer
                self.model_config = model_cfg
                self.param_counts = param_counts
                self.active_dtype = target_dtype
                self.active_device = str(device)
                self._stop_ids = stop_ids
                self.status = "ok"
                self.error = None
                logger.info(
                    "Loaded model from %s (dtype=%s, device=%s, rss=%.1f MB)",
                    ckpt_path,
                    target_dtype,
                    self.active_device,
                    get_process_rss_mb(),
                )
            except Exception as exc:
                self.model = None
                self.status = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                logger.exception("Failed to load inference model")

    @staticmethod
    def _count_model_params(cfg: ModelConfig, model: NanoForgeLM) -> dict[str, int]:
        # Dynamic int8 linear modules store packed weights outside model.parameters(),
        # so fall back to analytical count if parameters() omits Linear weights.
        seen: set[int] = set()
        total = 0
        for p in model.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        emb = cfg.vocab_size * cfg.d_model + (cfg.max_seq_len * cfg.d_model if cfg.pos_encoding == "learned" else 0)
        if total <= emb:
            ff_mult = 3 if cfg.mlp_type == "swiglu" else 2
            attn_per_layer = (
                cfg.d_model * (cfg.n_heads * cfg.head_dim)
                + 2 * cfg.d_model * (cfg.n_kv_heads * cfg.head_dim)
                + (cfg.n_heads * cfg.head_dim) * cfg.d_model
            )
            mlp_per_layer = ff_mult * cfg.d_model * cfg.d_ff
            norms_per_layer = 2 * cfg.d_model
            non_emb = cfg.n_layers * (attn_per_layer + mlp_per_layer + norms_per_layer) + cfg.d_model
            total = emb + non_emb
            return {"total": total, "embeddings": emb, "non_embedding": non_emb}
        return {"total": total, "embeddings": emb, "non_embedding": max(total - emb, 0)}

    def health(self) -> HealthResponse:
        return HealthResponse(
            status=self.status,
            model_loaded=self.is_loaded,
            checkpoint=self.settings.checkpoint_path,
            dtype=self.active_dtype,
            device=self.active_device,
            rss_mb=get_process_rss_mb(),
            error=self.error,
        )

    def info(self) -> InfoResponse:
        if self.model_config is not None and self.param_counts is not None:
            cfg = self.model_config
            total = self.param_counts["total"]
            specs = ModelSpecs(
                total_params=total,
                total_params_human=_format_param_human(total),
                non_embedding_params=self.param_counts["non_embedding"],
                embedding_params=self.param_counts["embeddings"],
                n_layers=cfg.n_layers,
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                gqa_ratio=f"{cfg.n_heads // cfg.n_kv_heads}:1",
                d_ff=cfg.d_ff,
                pos_encoding=cfg.pos_encoding,
                rope_theta=cfg.rope_theta,
                mlp_type=cfg.mlp_type,
                norm="RMSNorm",
                max_seq_len=cfg.max_seq_len,
                vocab_size=cfg.vocab_size,
                tie_weights=cfg.tie_weights,
            )
        else:
            specs = _DEFAULT_88M_SPECS

        return InfoResponse(
            name="nano-forge-88m",
            model_loaded=self.is_loaded,
            active_checkpoint=self.settings.checkpoint_path if self.is_loaded else None,
            active_mode=self.settings.default_mode,
            dtype=self.active_dtype,
            device=self.active_device,
            specs=specs,
            benchmarks=_BENCHMARKS,
        )

    def _prepare_prompt(self, request: GenerateRequest) -> tuple[str, list[int]]:
        assert self.tokenizer is not None and self.model_config is not None
        if request.mode == "sft":
            sys_prompt = request.system_prompt or self.settings.system_prompt
            prompt_text = format_sft_prompt(request.prompt, system_prompt=sys_prompt)
            prompt_ids = self.tokenizer.encode(prompt_text, allowed_special="all")
        else:
            prompt_text = request.prompt
            prompt_ids = self.tokenizer.encode(prompt_text, allowed_special="none")

        max_prompt = max(1, self.model_config.max_seq_len - 1)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        if not prompt_ids:
            raise ValueError("Encoded prompt produced 0 tokens")
        return prompt_text, prompt_ids

    def _iter_generation(
        self,
        request: GenerateRequest,
        should_stop: Callable[[], bool] | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield ('start', ...), ('token', ...), and ('done', ...) events from a single loop."""
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError(self.error or "Model is not loaded")

        prompt_text, prompt_ids = self._prepare_prompt(request)
        prompt_len = len(prompt_ids)
        yield ("start", {"prompt_tokens": prompt_len, "mode": request.mode})

        with self._gen_lock, torch.inference_mode():
            model = self.model
            tokenizer = self.tokenizer
            device = torch.device(self.active_device)
            param_dtype = next(model.parameters()).dtype

            max_total = prompt_len + request.max_new_tokens
            if model.config.pos_encoding == "learned":
                max_total = min(max_total, model.config.max_seq_len)
                max_new = max(0, max_total - prompt_len)
            else:
                max_new = request.max_new_tokens

            x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            kv_cache = model.allocate_kv_cache(
                batch_size=1,
                max_seq_len=max(max_total, prompt_len + 1),
                device=device,
                dtype=param_dtype,
            )

            stop_set = set(self._stop_ids)
            do_sample = request.temperature > 0.0
            top_k = request.top_k if request.top_k > 0 else None

            t0 = time.perf_counter()
            raw_ids: list[int] = []
            emitted_text = ""
            stop_reason = "max_new_tokens" if max_new > 0 else "max_seq_len"
            ttft_ms = 0.0

            if max_new > 0:
                logits, _ = model(x, kv_cache=kv_cache, start_pos=0)
                next_tok = sample_next_token(
                    logits[:, -1, :],
                    temperature=request.temperature,
                    top_k=top_k,
                    top_p=request.top_p,
                    do_sample=do_sample,
                )
                ttft_ms = (time.perf_counter() - t0) * 1000.0

                for step in range(max_new):
                    if should_stop is not None and should_stop():
                        stop_reason = "client_disconnected"
                        break

                    if step > 0:
                        logits, _ = model(
                            next_tok,
                            kv_cache=kv_cache,
                            start_pos=prompt_len + step - 1,
                        )
                        next_tok = sample_next_token(
                            logits[:, -1, :],
                            temperature=request.temperature,
                            top_k=top_k,
                            top_p=request.top_p,
                            do_sample=do_sample,
                        )

                    next_id = int(next_tok[0, 0].item())
                    if next_id in stop_set:
                        stop_reason = "stop_token"
                        break

                    raw_ids.append(next_id)
                    decoded = tokenizer.decode(raw_ids, skip_special_tokens=True)
                    safe_decoded = decoded.removesuffix("\ufffd")
                    delta = safe_decoded[len(emitted_text) :]
                    if delta:
                        emitted_text = safe_decoded
                        yield (
                            "token",
                            {"token": delta, "token_id": next_id, "step": len(raw_ids)},
                        )
                else:
                    if model.config.pos_encoding == "learned" and max_new < request.max_new_tokens:
                        stop_reason = "max_seq_len"

            generated_text = tokenizer.decode(raw_ids, skip_special_tokens=True)
            trailing = generated_text[len(emitted_text) :]
            if trailing:
                yield (
                    "token",
                    {
                        "token": trailing,
                        "token_id": raw_ids[-1] if raw_ids else -1,
                        "step": len(raw_ids),
                    },
                )

            elapsed_s = max(time.perf_counter() - t0, 1e-6)
            elapsed_ms = round(elapsed_s * 1000.0, 2)
            tokens_generated = len(raw_ids)
            tok_per_sec = round(tokens_generated / elapsed_s, 2) if tokens_generated > 0 else 0.0
            ast_valid, ast_error = validate_python_ast(
                generated_text,
                prompt=request.prompt,
                mode=request.mode,
            )

            done_payload = GenerateResponse(
                generated_text=generated_text,
                full_text=f"{prompt_text}{generated_text}",
                tokens_generated=tokens_generated,
                prompt_tokens=prompt_len,
                elapsed_ms=elapsed_ms,
                ttft_ms=round(ttft_ms, 2),
                tok_per_sec=tok_per_sec,
                stop_reason=stop_reason,
                ast_valid=ast_valid,
                ast_error=ast_error,
            ).model_dump()
            yield ("done", done_payload)

    def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Run synchronous completion and return GenerateResponse."""
        done_payload: dict[str, Any] | None = None
        for event_type, payload in self._iter_generation(request):
            if event_type == "done":
                done_payload = payload
        if done_payload is None:
            raise RuntimeError("Generation completed without final payload")
        return GenerateResponse(**done_payload)

    def stream_generate(
        self,
        request: GenerateRequest,
        should_stop: Callable[[], bool] | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield SSE (event_name, json_payload) pairs for streaming generation."""
        return self._iter_generation(request, should_stop=should_stop)
