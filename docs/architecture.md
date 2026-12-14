# `nano-forge-88m` Architecture & Systems Engineering Specification

## 1. Exact Parameter Count (`88,099,584` total / `75,516,672` non-embedding)

Verified by `tests/test_model_and_train.py::test_base_88m_exact_parameter_count`:

| Component | Dimensions / Formula | Parameters |
| :--- | :--- | ---: |
| Token Embeddings (tied with `lm_head.weight`) | `16,384 × 768` | 12,582,912 |
| Pre-Attn & Pre-MLP `RMSNorm` (`×12` layers) | `2 × 768 × 12` | 18,432 |
| Grouped-Query Attention (`n_q=12, n_kv=4, d_h=64`, `×12`) | `(768×768 + 768×256 + 768×256 + 768×768) × 12` | 18,874,368 |
| SwiGLU MLP (`d_ff=2048`, bias-free `w_gate, w_up, w_down`, `×12`) | `(3 × 768 × 2048) × 12` | 56,623,104 |
| Final `RMSNorm` | `768` | 768 |
| **Total (`base_88m`)** | | **88,099,584** |

Ablation parameter counts (`load_experiment_config`):
- `ablation_learned_pos`: `88,886,016` total (`13,369,344` embeddings including `1024 × 768 = 786,432` `pos_emb`, `75,516,672` non-embedding).
- `ablation_mha`: `97,536,768` total (`12,582,912` embeddings, `84,953,856` non-embedding; `n_kv_heads=12` adds `2 × 512 × 768 × 12 = 9,437,184` KV projection weights).

---

## 2. Model & Kernel Design Choices

- **Pre-Norm Residual Stream + `RMSNorm`:** `RMSNorm` promotes activations to `float32` before computing `rsqrt(mean(x^2) + eps)` to avoid `bfloat16` variance underflow, then casts back to input dtype. Residual output projections (`attn.o_proj` and `mlp.w_down`) use depth-scaled initialization `std = 0.02 / sqrt(2 * n_layers)`.
- **Rotary Position Embeddings (`RoPE`, `theta=10,000`):** Precomputed non-persistent `cos`/`sin` buffers up to `2 * max_seq_len` (`2048`), dynamically extending if `start_pos + seq_len` exceeds `_cached_len`. Applied in `float32` inside `apply_rotary_emb`.
- **Grouped-Query Attention (`3:1` GQA, `12` Q / `4` KV heads):** Backed by `torch.nn.functional.scaled_dot_product_attention`. Prefill (`start_pos == 0` and `attention_mask is None`) takes the fused `is_causal=True` FlashAttention/SDPA fast path; single-token cached decode (`t_q == 1`, no mask) uses `is_causal=False`; padded SFT batches build an explicit `(B, 1, t_q, t_kv)` causal + key-padding mask with an all-masked-row safety guard (`combined[..., 0:1] |= no_valid`) to prevent `NaN` softmax rows.
- **Explicit Preallocated `KVCache`:** Allocates `(B, n_kv_heads, max_seq_len, head_dim)` tensors once before decoding, eliminating `torch.cat` reallocations. Verified against full-sequence forward passes within `atol=1e-4, rtol=1e-4` across RoPE-GQA, RoPE-MHA, and LearnedPos-GQA in `tests/test_kv_cache.py`.
- **Optimizer Weight-Decay Partition:** `configure_optimizers` deduplicates tied parameters by `id(p)` and applies `weight_decay=0.1` strictly to `p.dim() >= 2` tensors while keeping 1D `RMSNorm` weights at `weight_decay=0.0`, using `fused=True` `AdamW` on CUDA.

---

## 3. Inference Profiling & Kernel-Launch Reality (`A100-SXM4-40GB`, `bfloat16`)

Measured via `benchmarks/profile_kv.py`:

| Experiment | Setting | KV ON Decode | KV OFF Decode | Speedup | KV Cache (MB) | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| KV Ablation (`B=1`) | `prompt=128, gen=128` | 77.7 tok/s | 75.0 tok/s | 1.04× | 3.00 MB | 0.182 GB |
| KV Ablation (`B=1`) | `prompt=1024, gen=128` | 75.7 tok/s | 75.5 tok/s | 1.00× | 13.50 MB | 0.223 GB |
| KV Ablation (`B=8`) | `prompt=128, gen=128` | 585.1 tok/s | 589.1 tok/s | 0.99× | 24.00 MB | 0.233 GB |
| KV Ablation (`B=8`) | `prompt=1024, gen=128` | **578.2 tok/s** | 384.8 tok/s | **1.50×** | 108.00 MB | 0.554 GB |
| **GQA-4 vs. MHA-12** | `B=32, 512+512=1024` | 2,359.2 tok/s | - | - | **384.00 MB** vs 1,152.00 MB (**3.00× smaller**) | **1.098 GB** vs 1.841 GB |

**Engineering takeaway:** At `B=1` on an A100 40GB, an 88M eager PyTorch model is **host kernel-launch bound** (~13 ms/step across 12 layers, capping `B=1` decode at ~76 tok/s regardless of KV caching). Once batch size and context grow (`B=8, prompt=1024`), uncached recomputation hits the quadratic attention/FFN compute wall (`384.8 tok/s`) and KV caching yields a **1.50×** speedup while reducing peak VRAM (`0.554 GB` vs `0.687 GB`). At `B=32, T=1024`, GQA-4 cuts KV-cache footprint by exactly **66.7%** (`384 MB` vs `1,152 MB`) with identical measured vs. analytical CUDA allocations.

---

## 4. Production Bugs Caught & Fixed During Real A100 Runs

1. **`restore_rng_state` CUDA `ByteTensor` failure on resume:** `torch.load(..., map_location=device)` moved saved `torch`/`cuda` RNG state tensors onto CUDA, causing `torch.set_rng_state` / `torch.cuda.set_rng_state_all` to raise `TypeError` (RNG state must be CPU `torch.uint8`). Fixed via `_to_cpu_byte_tensor()` in `src/nanoforge/train/utils.py` and guarded by `test_restore_rng_state_round_trip`.
2. **`_orig_mod.` prefix from `torch.compile()` checkpoints:** Pretraining saved `raw_model.state_dict()` cleanly, but any checkpoint saved from a compiled wrapper carries `_orig_mod.` keys. Both `load_model_from_checkpoint()` and `run_sft()` normalize keys with `k.replace("_orig_mod.", "")` and load onto CPU first to avoid double VRAM spikes from `optimizer_state_dict`.
3. **Teardown hang in `prepare_shards.py` & `sft_dataset.py`:** Hugging Face `datasets` / `pyarrow` / `fsspec` background threads occasionally stalled Python interpreter shutdown after writing all files cleanly. Fixed by `fsync()`ing outputs/manifests and exiting via `os._exit(0)` after verifying non-empty outputs.
4. **SFT eval cadence & weight decay mismatch:** Early SFT config/runner drifted from `eval_fraction=0.25` and `weight_decay=0.1`; aligned `configs/sft_python.yaml` and `src/nanoforge/train/sft.py` with unit test coverage in `tests/test_sft_masking.py`.
5. **Failure-mode diagnostics on 88M Python SFT (`eval_python.py`):** SFT increased AST validity (`84% -> 94%`), `pass@1` (`2% -> 12%`), and clean `<|end_turn|>` termination (`0 -> 47/50`). However, **12 of 25** SFT `runtime_error`s were `NameError`s—often where the function body itself was correct (e.g. `remove_none`, `celsius_to_fahrenheit`), but the Alpaca-trained model appended an unguarded driver call (`print(remove_none(items))`) or used `List[...]` without importing `typing.List`. Future scale-up / `L2` QLoRA & `S1` vLLM serving should strip trailing driver examples during SFT curation and apply CUDA Graphs / paged attention to eliminate the eager `B=1` launch bottleneck.
