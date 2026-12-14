from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from nanoforge.config import ModelConfig, SFTExperimentConfig, load_sft_config
from nanoforge.data.sft_dataset import SFTDataset, collate_sft_batch
from nanoforge.model.transformer import NanoForgeLM
from nanoforge.tokenizer import load_tokenizer
from nanoforge.tokenizer.special_tokens import PAD_TOKEN
from nanoforge.train.utils import (
    JSONLLogger,
    get_cosine_lr,
    get_peak_vram_gb,
    maybe_unassign_colab,
    resolve_amp_context,
    save_checkpoint_atomic,
    set_seed,
)


@torch.no_grad()
def evaluate_sft(
    model: NanoForgeLM,
    val_loader: DataLoader,
    device: torch.device,
    amp_ctx,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    try:
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with amp_ctx:
                _, loss = model(input_ids, targets=targets, attention_mask=attention_mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite SFT validation loss: {loss.item()}")
            total_loss += float(loss.item())
            n_batches += 1
    finally:
        model.train()
    mean_loss = total_loss / max(n_batches, 1)
    return mean_loss, math.exp(min(mean_loss, 20.0))


def run_sft(cfg: SFTExperimentConfig) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    set_seed(cfg.seed)
    scfg = cfg.sft
    output_dir = Path(scfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    logger = JSONLLogger(metrics_path)

    amp_ctx, eff_dtype, use_scaler = resolve_amp_context(scfg.dtype, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    base_ckpt = torch.load(scfg.base_checkpoint, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**base_ckpt["model_config"])
    model = NanoForgeLM(model_cfg).to(device)
    state = {k.replace("_orig_mod.", ""): v for k, v in base_ckpt["model_state_dict"].items()}
    model.load_state_dict(state, strict=True)
    del base_ckpt, state
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    param_counts = model.count_parameters()

    tokenizer = load_tokenizer(scfg.tokenizer_dir, prefer_fast=False)
    pad_id = tokenizer.token_to_id(PAD_TOKEN)

    sft_dir = Path(scfg.sft_data_dir)
    train_ds = SFTDataset.from_jsonl(
        sft_dir / "train_sft.jsonl",
        tokenizer=tokenizer,
        max_seq_len=scfg.max_seq_len,
        system_prompt=scfg.system_prompt,
    )
    val_ds = SFTDataset.from_jsonl(
        sft_dir / "val_sft.jsonl",
        tokenizer=tokenizer,
        max_seq_len=scfg.max_seq_len,
        system_prompt=scfg.system_prompt,
    )

    collate_fn = partial(collate_sft_batch, pad_id=pad_id)
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=scfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=scfg.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=pin_mem,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / scfg.grad_accum_steps))
    total_steps = steps_per_epoch * scfg.epochs
    warmup_steps = max(1, int(total_steps * scfg.warmup_ratio))
    eval_steps: set[int] = set()
    if scfg.eval_fraction > 0:
        n_evals_per_epoch = max(1, round(1.0 / scfg.eval_fraction))
        for ep_idx in range(scfg.epochs):
            ep_base = ep_idx * steps_per_epoch
            for k in range(1, n_evals_per_epoch + 1):
                step_in_ep = min(
                    steps_per_epoch,
                    max(1, round(steps_per_epoch * k / n_evals_per_epoch)),
                )
                eval_steps.add(ep_base + step_in_ep)
    eval_steps.add(total_steps)

    optimizer = model.configure_optimizers(
        lr=scfg.max_lr,
        weight_decay=scfg.weight_decay,
        betas=(scfg.beta1, scfg.beta2),
        device_type=device.type,
    )

    print(
        f"[sft] {cfg.run_name} | device={device} | dtype={eff_dtype} | "
        f"params={param_counts['total']:,} (non-emb={param_counts['non_embedding']:,}) | "
        f"train={len(train_ds):,} | val={len(val_ds):,} | epochs={scfg.epochs} | "
        f"steps_per_epoch={steps_per_epoch} | total_steps={total_steps} | "
        f"warmup_steps={warmup_steps} | max_lr={scfg.max_lr:.2e} | wd={scfg.weight_decay} | "
        f"eval_steps={sorted(eval_steps)}"
    )

    best_val_loss = float("inf")
    global_step = 0

    def _save(filename: str) -> Path:
        payload = {
            "step": global_step,
            "best_val_loss": best_val_loss,
            "run_name": cfg.run_name,
            "model_config": asdict(model_cfg),
            "sft_config": asdict(scfg),
            "model_state_dict": model.state_dict(),
        }
        return save_checkpoint_atomic(payload, output_dir / filename)

    try:
        init_val_loss, init_val_ppl = evaluate_sft(model, val_loader, device, amp_ctx)
        init_vram = round(get_peak_vram_gb(device), 3)
        logger.log(
            {
                "type": "eval",
                "epoch": 0.0,
                "step": 0,
                "train_loss": None,
                "val_loss": round(init_val_loss, 5),
                "val_ppl": round(init_val_ppl, 3),
                "lr": 0.0,
                "peak_vram_gb": init_vram,
                "best_val_loss": round(init_val_loss, 5),
            }
        )
        print(
            f"[sft-eval] ep 0.00 | step    0/{total_steps} | "
            f"val_loss {init_val_loss:.4f} | val_ppl {init_val_ppl:.2f} | "
            f"lr 0.00e+00 | vram {init_vram:.2f}GB"
        )

        model.train()
        eval_window_loss = 0.0
        eval_window_steps = 0
        for epoch in range(1, scfg.epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            micro_count = 0
            t0 = time.perf_counter()

            for batch_idx, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)

                window_start = ((batch_idx - 1) // scfg.grad_accum_steps) * scfg.grad_accum_steps
                micro_batches_in_step = min(scfg.grad_accum_steps, len(train_loader) - window_start)

                with amp_ctx:
                    _, loss = model(input_ids, targets=targets, attention_mask=attention_mask)
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f"Non-finite SFT micro-batch loss at epoch {epoch}, batch {batch_idx}: {loss.item()}"
                        )
                    scaled_loss = loss / micro_batches_in_step

                accum_loss += float(loss.item())
                micro_count += 1

                if scaler is not None and use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                is_step = (batch_idx % scfg.grad_accum_steps == 0) or (batch_idx == len(train_loader))
                if not is_step:
                    continue

                global_step += 1
                lr = get_cosine_lr(
                    step=global_step - 1,
                    warmup_steps=warmup_steps,
                    max_steps=total_steps,
                    max_lr=scfg.max_lr,
                    min_lr=scfg.min_lr,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                if scaler is not None and use_scaler:
                    scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), scfg.grad_clip))
                if not use_scaler and not math.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite SFT grad_norm at step {global_step}: {grad_norm}")

                if scaler is not None and use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                mean_step_loss = accum_loss / max(micro_count, 1)
                if not math.isfinite(mean_step_loss):
                    raise RuntimeError(f"Non-finite SFT train loss at step {global_step}: {mean_step_loss}")
                accum_loss = 0.0
                micro_count = 0
                eval_window_loss += mean_step_loss
                eval_window_steps += 1
                frac_epoch = round(global_step / steps_per_epoch, 4)

                if global_step % scfg.log_interval == 0 or global_step == 1 or global_step == total_steps:
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    vram_gb = round(get_peak_vram_gb(device), 3)
                    rec = {
                        "type": "train",
                        "epoch": frac_epoch,
                        "step": global_step,
                        "train_loss": round(mean_step_loss, 5),
                        "lr": lr,
                        "grad_norm": round(grad_norm, 4),
                        "peak_vram_gb": vram_gb,
                        "elapsed_s": round(elapsed, 2),
                    }
                    logger.log(rec)
                    print(
                        f"[sft] ep {epoch}/{scfg.epochs} ({frac_epoch:.2f}) | step {global_step:4d}/{total_steps} | "
                        f"loss {mean_step_loss:.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f} | vram {vram_gb:.2f}GB"
                    )

                if global_step in eval_steps:
                    window_train_loss = eval_window_loss / max(eval_window_steps, 1)
                    eval_window_loss = 0.0
                    eval_window_steps = 0
                    val_loss, val_ppl = evaluate_sft(model, val_loader, device, amp_ctx)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        saved = _save("best.pt")
                        print(f"[sft-ckpt] New best val_loss={best_val_loss:.4f} -> {saved}")
                    eval_vram = round(get_peak_vram_gb(device), 3)
                    logger.log(
                        {
                            "type": "eval",
                            "epoch": frac_epoch,
                            "step": global_step,
                            "train_loss": round(window_train_loss, 5),
                            "val_loss": round(val_loss, 5),
                            "val_ppl": round(val_ppl, 3),
                            "lr": lr,
                            "peak_vram_gb": eval_vram,
                            "best_val_loss": round(best_val_loss, 5),
                        }
                    )
                    print(
                        f"[sft-eval] ep {frac_epoch:.2f} | step {global_step:4d}/{total_steps} | "
                        f"train_loss {window_train_loss:.4f} | val_loss {val_loss:.4f} | "
                        f"val_ppl {val_ppl:.2f} | lr {lr:.2e} | vram {eval_vram:.2f}GB"
                    )

        final_ckpt = _save("final.pt")
        print(f"[sft] Complete. Best: {output_dir / 'best.pt'} | Final: {final_ckpt}")
        return output_dir / "best.pt"
    finally:
        maybe_unassign_colab(scfg.auto_unassign)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Supervised Fine-Tuning (SFT) on NanoForgeLM")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--base-checkpoint", type=str, default=None)
    parser.add_argument("--sft-data-dir", type=str, default=None)
    parser.add_argument("--tokenizer-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--dtype", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--auto-unassign", action="store_true")
    args = parser.parse_args()

    cfg = load_sft_config(args.config)
    if args.base_checkpoint is not None:
        cfg.sft.base_checkpoint = args.base_checkpoint
    if args.sft_data_dir is not None:
        cfg.sft.sft_data_dir = args.sft_data_dir
    if args.tokenizer_dir is not None:
        cfg.sft.tokenizer_dir = args.tokenizer_dir
    if args.output_dir is not None:
        cfg.sft.output_dir = args.output_dir
    if args.dtype is not None:
        cfg.sft.dtype = args.dtype  # type: ignore[assignment]
    if args.epochs is not None:
        cfg.sft.epochs = args.epochs
    if args.max_seq_len is not None:
        cfg.sft.max_seq_len = args.max_seq_len
    if args.auto_unassign:
        cfg.sft.auto_unassign = True

    run_sft(cfg)


if __name__ == "__main__":
    main()
