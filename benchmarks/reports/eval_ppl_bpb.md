# Held-Out Validation PPL, BPB & RoPE Length Extrapolation (`val_000.bin`)

| Checkpoint | Pos Enc | Seq Len | Status | Val Loss | Val PPL | Val BPB | Bytes/Tok | Tokens Eval |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `base_88m_1.8b` | rope | 1024 | ok | 1.8541 | 6.39 | 0.7068 | 3.785 | 6,553,600 |
| `base_88m_1.8b` | rope | 1536 | ok | 2.0758 | 7.97 | 0.7915 | 3.784 | 6,537,216 |
| `sft_python` | rope | 1024 | ok | 1.9486 | 7.02 | 0.7428 | 3.785 | 6,553,600 |
| `sft_python` | rope | 1536 | ok | 2.1885 | 8.92 | 0.8345 | 3.784 | 6,537,216 |
| `base_88m_300m` | rope | 1024 | ok | 2.3434 | 10.42 | 0.8933 | 3.785 | 6,553,600 |
| `base_88m_300m` | rope | 1536 | ok | 2.4362 | 11.43 | 0.9289 | 3.784 | 6,537,216 |
| `ablation_learned_pos_300m` | learned | 1024 | ok | 2.4293 | 11.35 | 0.9260 | 3.785 | 6,553,600 |
| `ablation_learned_pos_300m` | learned | 1536 | unsupported | - | - | - | - | - |
| `ablation_mha_300m` | rope | 1024 | ok | 2.3366 | 10.35 | 0.8907 | 3.785 | 6,553,600 |
| `ablation_mha_300m` | rope | 1536 | ok | 2.4303 | 11.36 | 0.9267 | 3.784 | 6,537,216 |

## RoPE Extrapolation Breakdown (`[0:1024]` vs `[1024:end]`)

| Checkpoint | Seq Len | Prefix `[0:1024]` PPL | Extrap `[1024:end]` PPL | Full Seq PPL |
| :--- | ---: | ---: | ---: | ---: |
| `base_88m_1.8b` | 1536 | 6.38 | 12.44 | 7.97 |
| `sft_python` | 1536 | 7.01 | 14.45 | 8.92 |
| `base_88m_300m` | 1536 | 10.39 | 13.82 | 11.43 |
| `ablation_mha_300m` | 1536 | 10.32 | 13.77 | 11.36 |
