# Base vs. SFT Python Execution Benchmark

| Model | Mode | Tasks | AST Valid (%) | pass@1 (%) | pass@5 (%) | pass@1 or 5 (%) | Elapsed (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_step_006870.pt` | base | 50 | 84.00% | 2.00% | 6.00% | 6.00% | 250.6 |
| `sft_best.pt` | sft | 50 | 94.00% | 12.00% | 10.00% | 16.00% | 147.4 |

## Greedy pass@1 Failure-Mode Breakdown

| Model | Mode | Pass | Syntax Error | Wrong Logic (Assertion) | Runtime Error | Timeout |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `base_step_006870.pt` | base | 1 | 8 | 28 | 13 | 0 |
| `sft_best.pt` | sft | 6 | 3 | 16 | 25 | 0 |
