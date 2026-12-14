from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nanoforge.config import ModelConfig
from nanoforge.data.sft_dataset import format_sft_prompt
from nanoforge.model.transformer import NanoForgeLM
from nanoforge.tokenizer import load_tokenizer
from nanoforge.tokenizer.special_tokens import END_TURN_TOKEN, EOT_TOKEN


@dataclass
class GenerationConfig:
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_k: int | None = 50
    top_p: float | None = 0.95
    do_sample: bool = True
    use_cache: bool = True
    stop_token_ids: tuple[int, ...] = ()


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    do_sample: bool = True,
) -> torch.Tensor:
    """Select next token IDs from (B, V) logits via greedy or temp + top-k + top-p sampling."""
    if not do_sample or temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits.float() / temperature

    if top_k is not None and 0 < top_k < scaled.size(-1):
        kth_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
        cutoff = kth_vals[:, -1].unsqueeze(-1)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
        remove_mask[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_indices, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.inference_mode()
def generate_tokens(
    model: NanoForgeLM,
    input_ids: torch.Tensor,
    gen_cfg: GenerationConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Autoregressively generate tokens with optional preallocated KV cache and latency telemetry."""
    model.eval()
    device = input_ids.device
    bsz, prompt_len = input_ids.shape
    max_total = prompt_len + gen_cfg.max_new_tokens
    if model.config.pos_encoding == "learned":
        max_total = min(max_total, model.config.max_seq_len)
        max_new = max(0, max_total - prompt_len)
    else:
        max_new = gen_cfg.max_new_tokens

    stop_set = set(gen_cfg.stop_token_ids)
    generated = input_ids.clone()
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    kv_cache = None
    if gen_cfg.use_cache:
        param_dtype = next(model.parameters()).dtype
        kv_cache = model.allocate_kv_cache(
            batch_size=bsz,
            max_seq_len=max(max_total, prompt_len + 1),
            device=device,
            dtype=param_dtype,
        )
        logits, _ = model(generated, kv_cache=kv_cache, start_pos=0)
    else:
        logits, _ = model(generated)

    next_tok = sample_next_token(
        logits[:, -1, :],
        temperature=gen_cfg.temperature,
        top_k=gen_cfg.top_k,
        top_p=gen_cfg.top_p,
        do_sample=gen_cfg.do_sample,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_first = time.perf_counter()
    ttft_ms = (t_first - t0) * 1000.0

    if max_new == 0:
        return generated, {"ttft_ms": ttft_ms, "decode_tok_s": 0.0, "tokens_generated": 0.0}

    generated = torch.cat([generated, next_tok], dim=1)
    tokens_done = 1
    if stop_set:
        for b in range(bsz):
            if int(next_tok[b, 0].item()) in stop_set:
                finished[b] = True

    decode_start = time.perf_counter()
    for step in range(1, max_new):
        if finished.all():
            break
        if kv_cache is not None:
            logits, _ = model(next_tok, kv_cache=kv_cache, start_pos=prompt_len + step - 1)
        else:
            ctx = generated[:, -model.config.max_seq_len :]
            logits, _ = model(ctx)

        next_tok = sample_next_token(
            logits[:, -1, :],
            temperature=gen_cfg.temperature,
            top_k=gen_cfg.top_k,
            top_p=gen_cfg.top_p,
            do_sample=gen_cfg.do_sample,
        )
        generated = torch.cat([generated, next_tok], dim=1)
        tokens_done += 1
        if stop_set:
            for b in range(bsz):
                if int(next_tok[b, 0].item()) in stop_set:
                    finished[b] = True

    if device.type == "cuda":
        torch.cuda.synchronize()
    decode_elapsed = max(time.perf_counter() - decode_start, 1e-6)
    decode_tokens = max(tokens_done - 1, 0) * bsz
    stats = {
        "ttft_ms": ttft_ms,
        "decode_tok_s": decode_tokens / decode_elapsed if decode_tokens > 0 else 0.0,
        "tokens_generated": float(tokens_done),
    }
    return generated, stats


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> NanoForgeLM:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**ckpt["model_config"])
    model = NanoForgeLM(model_cfg)
    state_dict = ckpt["model_state_dict"]
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned, strict=True)
    del ckpt, state_dict, cleaned
    if dtype is not None:
        model = model.to(device=device, dtype=dtype)
    else:
        model = model.to(device=device)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text/Python code with a trained NanoForgeLM")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--chat", action="store_true", help="Wrap prompt in SFT chat template")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.tokenizer_dir, prefer_fast=False)
    model = load_model_from_checkpoint(args.checkpoint, device=device)

    prompt_text = format_sft_prompt(args.prompt) if args.chat else args.prompt
    prompt_ids = tokenizer.encode(prompt_text, allowed_special="all")
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    stop_ids = tuple(
        tokenizer.token_to_id(t)
        for t in (EOT_TOKEN, END_TURN_TOKEN)
        if t in tokenizer.special_tokens
    )
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=0.0 if args.greedy else args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        do_sample=not args.greedy,
        use_cache=not args.no_cache,
        stop_token_ids=stop_ids,
    )
    out_ids, stats = generate_tokens(model, x, gen_cfg)
    completion = tokenizer.decode(out_ids[0, len(prompt_ids) :].tolist(), skip_special_tokens=True)
    print(completion)
    print(
        f"\n[stats] ttft={stats['ttft_ms']:.1f}ms | "
        f"decode={stats['decode_tok_s']:.1f} tok/s | "
        f"generated={int(stats['tokens_generated'])} toks"
    )


if __name__ == "__main__":
    main()
