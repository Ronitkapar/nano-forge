# `nano-forge-88m` Architecture Specification

## Exact Parameter Count (`88,099,584` total / `75,516,672` non-embedding)

| Component | Dimensions | Parameters |
| :--- | :--- | ---: |
| Token Embeddings (tied with LM Head) | `16,384 × 768` | 12,582,912 |
| Pre-Attn & Pre-MLP RMSNorm (×12 layers) | `2 × 768 × 12` | 18,432 |
| Grouped-Query Attention (`n_q=12, n_kv=4, d_h=64`, ×12) | `(768² + 768² + 2×768×256) × 12` | 18,874,368 |
| SwiGLU MLP (`d_ff=2048`, bias-free, ×12) | `(3 × 768 × 2048) × 12` | 56,623,104 |
| Final RMSNorm | `768` | 768 |
| **Total** | | **88,099,584** |

## Design Choices
* **Pre-Norm Residual Stream + RMSNorm:** Variance computed in `float32` to prevent `bfloat16` underflow. Residual output projections (`o_proj`, `w_down`) are initialized with `std = 0.02 / sqrt(2 * n_layers)`.
* **RoPE (`theta = 10,000`):** Precomputed up to `2 * max_seq_len` (2048) for length-extrapolation evaluation.
* **GQA (3:1 ratio):** 12 query heads sharing 4 KV heads reduces KV-cache VRAM by 66.7% relative to standard MHA.
* **Explicit Preallocated KV Cache:** Eliminates per-token tensor reallocations during autoregressive decode and is verified against full-sequence forward passes (`atol=1e-4`) in `tests/test_kv_cache.py`.
