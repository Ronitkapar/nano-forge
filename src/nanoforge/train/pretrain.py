from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from nanoforge.config import ExperimentConfig, load_experiment_config
from nanoforge.data.dataset import build_pretrain_dataloader
from nanoforge.model.generate import GenerationConfig, generate_tokens
from nanoforge.model.transformer import NanoForgeLM
from nanoforge.tokenizer import load_tokenizer
from nanoforge.tokenizer.special_tokens import EOT_TOKEN
from nanoforge.train.utils import (
    JSONLLogger,
    estimate_mfu,
    get_cosine_lr,
    get_peak_vram_gb,
    get_rng_state,
    maybe_unassign_colab,
    resolve_amp_context,
    restore_rng_state,
    save_checkpoint_atomic,
    set_seed,
)

QUALITATIVE_PROMPTS = (
    "def binary_search(nums: list[int], target: int) -> int:\n    ",
    "# Compute Fibonacci numbers iteratively\ndef fibonacci(n: int) -> list[int]:\n",
)


@torch.no_grad()
def evaluate_validation(
    model: NanoForgeLM,
    val_loader,
    eval_batches: int,
    device: torch.device,
    amp_ctx,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    val_iter = iter(val_loader)
    for _ in range(eval_batches):
        x, y = next(val_iter)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with amp_ctx:
            _, loss = model(x, targets=y)
        losses.append(float(loss.item()))
    model.train()
    mean_loss = sum(losses) / max(len(losses), 1)
    ppl = math.exp(min(mean_loss, 20.0))
    return mean_loss, ppl


def run_qualitative_samples(
    model: NanoForgeLM,
    tokenizer,
    device: torch.device,
    step: int,
) -> None:
    if tokenizer is None:
        return
    stop_ids = (
        (tokenizer.token_to_id(EOT_TOKEN),) if EOT_TOKEN in tokenizer.special_tokens else ()
    )
    gen_cfg = GenerationConfig(
        max_new_tokens=48,
        temperature=0.2,
        top_k=40,
        top_p=0.95,
        do_sample=True,
        use_cache=True,
        stop_token_ids=stop_ids,
    )
    print(f"\n--- Qualitative Samples @ Step {step} ---")
    for prompt in QUALITATIVE_PROMPTS:
        ids = tokenizer.encode(prompt, allowed_special="none")
        if not ids:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out_ids, _ = generate_tokens(model, x, gen_cfg)
        decoded = tokenizer.decode(out_ids[0].tolist(), skip_special_tokens=True)
        print(decoded[:280].replace("\n", "\\n"))
    print("---------------------------------------\n")
    model.train()


def pretrain(cfg: ExperimentConfig, resume_path: str | None = None) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    set_seed(cfg.seed)
    tcfg = cfg.train
    mcfg = cfg.model

    output_dir = Path(tcfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = JSONLLogger(output_dir / "metrics.jsonl")

    amp_ctx, eff_dtype, use_scaler = resolve_amp_context(tcfg.dtype, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    raw_model = NanoForgeLM(mcfg).to(device)
    param_counts = raw_model.count_parameters()
    print(
        f"[pretrain] {cfg.run_name} | device={device} | dtype={eff_dtype} | "
        f"params={param_counts['total']:,} (non-emb={param_counts['non_embedding']:,})"
    )

    optimizer = raw_model.configure_optimizers(
        lr=tcfg.max_lr,
        weight_decay=tcfg.weight_decay,
        betas=(tcfg.beta1, tcfg.beta2),
        device_type=device.type,
    )

    start_step = 0
    best_val_loss = float("inf")
    tokens_per_step = tcfg.batch_size * tcfg.grad_accum_steps * mcfg.max_seq_len

    candidate_resume = Path(resume_path) if resume_path else (output_dir / "latest.pt")
    if candidate_resume.exists():
        print(f"[pretrain] Resuming from checkpoint: {candidate_resume}")
        ckpt = torch.load(candidate_resume, map_location=device, weights_only=False)
        state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
        raw_model.load_state_dict(state, strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        restore_rng_state(ckpt.get("rng_state", {}))
        print(f"[pretrain] Resumed at step={start_step} (tokens_seen={start_step * tokens_per_step:,})")

    model: torch.nn.Module = raw_model
    if tcfg.torch_compile and device.type == "cuda":
        print("[pretrain] Compiling model with torch.compile()...")
        model = torch.compile(raw_model)

    tokenizer = None
    tok_dir = Path(tcfg.tokenizer_dir)
    if (tok_dir / "vocab.json").exists():
        tokenizer = load_tokenizer(tok_dir, prefer_fast=False)

    start_sample_idx = start_step * tcfg.batch_size * tcfg.grad_accum_steps
    train_loader = build_pretrain_dataloader(
        data_dir=tcfg.data_dir,
        split="train",
        seq_len=mcfg.max_seq_len,
        batch_size=tcfg.batch_size,
        seed=cfg.seed,
        start_sample_idx=start_sample_idx,
        num_workers=tcfg.num_workers,
        shuffle=True,
    )
    val_loader = build_pretrain_dataloader(
        data_dir=tcfg.data_dir,
        split="val",
        seq_len=mcfg.max_seq_len,
        batch_size=tcfg.batch_size,
        seed=cfg.seed + 1,
        start_sample_idx=0,
        num_workers=0,
        shuffle=False,
    )

    stop_step = tcfg.effective_stop_step
    train_iter = iter(train_loader)
    milestone_set = set(tcfg.milestone_steps)
    current_step = start_step

    def _save_state(step_num: int, filename: str) -> Path:
        payload = {
            "step": step_num,
            "tokens_seen": step_num * tokens_per_step,
            "best_val_loss": best_val_loss,
            "run_name": cfg.run_name,
            "model_config": asdict(mcfg),
            "train_config": asdict(tcfg),
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng_state": get_rng_state(),
        }
        saved = save_checkpoint_atomic(payload, output_dir / filename)
        print(f"[ckpt] Saved {saved}")
        return saved

    try:
        model.train()
        window_t0 = time.perf_counter()
        window_tokens = 0
        steady_t0: float | None = None

        for step in range(start_step + 1, stop_step + 1):
            current_step = step
            lr = get_cosine_lr(
                step=step - 1,
                warmup_steps=tcfg.warmup_steps,
                max_steps=tcfg.max_steps,
                max_lr=tcfg.max_lr,
                min_lr=tcfg.min_lr,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(tcfg.grad_accum_steps):
                x, y = next(train_iter)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with amp_ctx:
                    _, loss = model(x, targets=y)
                    scaled_loss = loss / tcfg.grad_accum_steps
                accum_loss += float(loss.item()) / tcfg.grad_accum_steps

                if scaler is not None and use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            if not math.isfinite(accum_loss):
                raise RuntimeError(f"Non-finite train loss at step {step}: {accum_loss}")

            if scaler is not None and use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tcfg.grad_clip))

            if scaler is not None and use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            window_tokens += tokens_per_step

            ran_periodic_io = False
            if (
                step % tcfg.log_interval == 0
                or step == 1
                or step == start_step + 1
                or step == stop_step
                or step in milestone_set
            ):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = max(time.perf_counter() - window_t0, 1e-6)
                tok_s = window_tokens / elapsed
                mfu = estimate_mfu(param_counts["non_embedding"], tok_s, device)
                vram_gb = get_peak_vram_gb(device)
                pct = 100.0 * step / max(stop_step, 1)
                if steady_t0 is not None and step > start_step + 1:
                    steps_elapsed = step - (start_step + 1)
                    sec_per_step = max(time.perf_counter() - steady_t0, 1e-6) / steps_elapsed
                    eta_min = ((stop_step - step) * sec_per_step) / 60.0
                    eta_str = f"{eta_min:.1f}m"
                else:
                    eta_str = "--"
                rec = {
                    "type": "train",
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "train_loss": round(accum_loss, 5),
                    "lr": lr,
                    "grad_norm": round(grad_norm, 4),
                    "tokens_per_sec": round(tok_s, 1),
                    "mfu": round(mfu, 4),
                    "peak_vram_gb": round(vram_gb, 3),
                }
                logger.log(rec)
                print(
                    f"step {step:5d}/{stop_step} ({pct:5.1f}%) | tok {rec['tokens_seen']/1e6:7.1f}M | "
                    f"loss {accum_loss:.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f} | "
                    f"{tok_s:,.0f} tok/s | MFU {mfu*100:.1f}% | VRAM {vram_gb:.2f}GB | ETA {eta_str}"
                )
                window_t0 = time.perf_counter()
                window_tokens = 0
                if steady_t0 is None and step == start_step + 1:
                    steady_t0 = time.perf_counter()

            if step % tcfg.eval_interval == 0 or step == stop_step or step in milestone_set:
                val_loss, val_ppl = evaluate_validation(
                    raw_model, val_loader, tcfg.eval_batches, device, amp_ctx
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                eval_rec = {
                    "type": "eval",
                    "step": step,
                    "tokens_seen": step * tokens_per_step,
                    "val_loss": round(val_loss, 5),
                    "val_ppl": round(val_ppl, 3),
                    "best_val_loss": round(best_val_loss, 5),
                }
                logger.log(eval_rec)
                print(
                    f"[eval] step {step:5d} | val_loss {val_loss:.4f} | "
                    f"val_ppl {val_ppl:.2f} | best {best_val_loss:.4f}"
                )
                run_qualitative_samples(raw_model, tokenizer, device, step)
                ran_periodic_io = True

            if step % tcfg.checkpoint_interval == 0 or step == stop_step:
                _save_state(step, "latest.pt")
                ran_periodic_io = True

            if step in milestone_set:
                _save_state(step, f"step_{step:06d}.pt")
                ran_periodic_io = True

            if ran_periodic_io:
                window_t0 = time.perf_counter()
                window_tokens = 0

        return output_dir / "latest.pt"
    except Exception:
        if current_step > start_step:
            print("[pretrain] Exception caught; flushing emergency checkpoint before exit...")
            _save_state(current_step, "emergency_latest.pt")
        raise
    finally:
        maybe_unassign_colab(tcfg.auto_unassign)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain NanoForgeLM from YAML config")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--tokenizer-dir", type=str, default=None)
    parser.add_argument("--dtype", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--stop-at-step", type=int, default=None)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--auto-unassign", action="store_true")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    if args.data_dir is not None:
        cfg.train.data_dir = args.data_dir
    if args.output_dir is not None:
        cfg.train.output_dir = args.output_dir
    if args.tokenizer_dir is not None:
        cfg.train.tokenizer_dir = args.tokenizer_dir
    if args.dtype is not None:
        cfg.train.dtype = args.dtype  # type: ignore[assignment]
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    if args.stop_at_step is not None:
        cfg.train.stop_at_step = args.stop_at_step
    if args.no_compile:
        cfg.train.torch_compile = False
    if args.auto_unassign:
        cfg.train.auto_unassign = True

    pretrain(cfg, resume_path=args.resume)


if __name__ == "__main__":
    main()
