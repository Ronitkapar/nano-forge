# Inference & KV-Cache Profile (`NVIDIA A100-SXM4-40GB`, `torch.bfloat16`)

## 1. KV-Cache ON vs. OFF (`base_88m` GQA-4, `B=1`, `gen_tokens=128`)

| Prompt Len | KV ON TTFT (ms) | KV OFF TTFT (ms) | KV ON Decode (tok/s) | KV OFF Decode (tok/s) | Speedup | Peak VRAM ON (GB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 15.28 | 13.38 | 77.7 | 75.0 | 1.04x | 0.182 |
| 512 | 26.60 | 13.46 | 75.3 | 73.8 | 1.02x | 0.200 |
| 1024 | 15.14 | 13.60 | 75.7 | 75.5 | 1.00x | 0.223 |

## 2. KV-Cache ON vs. OFF (`base_88m` GQA-4, `B=8`, `gen_tokens=128`)

| Prompt Len | KV ON TTFT (ms) | KV OFF TTFT (ms) | KV ON Decode (tok/s) | KV OFF Decode (tok/s) | Speedup | Peak VRAM ON (GB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 15.30 | 13.82 | 585.1 | 589.1 | 0.99x | 0.233 |
| 512 | 16.06 | 14.48 | 572.4 | 561.5 | 1.02x | 0.373 |
| 1024 | 23.04 | 22.37 | 578.2 | 384.8 | 1.50x | 0.554 |

## 3. GQA-4 vs. MHA-12 (`B=32`, `prompt=512`, `gen=512`, `total_seq_len=1024`)

| Model | KV Heads | TTFT (ms) | Decode (tok/s) | Analytical KV (MB) | Measured KV (MB) | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GQA-4 (base_88m) | 4 | 42.59 | 2359.2 | 384.00 | 384.00 | 1.098 |
| MHA-12 (ablation_mha) | 12 | 54.16 | 2549.6 | 1152.00 | 1152.00 | 1.841 |

KV-cache memory reduction: **3.00x** (**66.7%** savings).
