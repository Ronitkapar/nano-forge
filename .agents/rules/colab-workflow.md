---
trigger: always_on
description: Google Colab launch handoff and REST-only observation workflow for nano-forge
---

# Google Colab Workflow (`nano-forge`)

In this environment, the sandbox proxy blocks WebSocket upgrades (`colab ssh`, `colab exec` return `403 Forbidden`), while HTTPS REST commands (`colab sessions`, `colab usage`, `colab ls`, `colab download`, `colab stop`) work. Never attempt to bypass the proxy.

## 1. Local Pre-Flight First (Zero Idle GPU Waste)
- Complete all code inspection, config checks, local unit tests, tarball packaging (`/tmp/nano-forge.tar.gz`), and standalone launcher scripts (`set -euo pipefail`, `nohup`, Drive atomic checkpoints) **before** asking the user to allocate a Colab GPU.
- Never allocate a billable GPU session (`colab new --gpu ...`) from the agent shell when WebSocket execution is blocked.

## 2. Host-Terminal Launch Handoff (User Runs)
Provide the user with exact sequential commands and expected outputs for each step:
1. `colab sessions` — confirm no stray active sessions.
2. `colab new -s <session> --gpu <gpu>` — allocate target GPU (fallback only as approved).
3. `colab ssh -s <session> -- 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'` — verify hardware; run `colab stop -s <session>` immediately if wrong GPU/CPU.
4. `colab drivemount -s <session>` and verify required `/content/drive/MyDrive/nano-forge/...` paths exist.
5. `colab upload -s <session> <local_path> content/<remote_name>` — upload packaged repo and launcher script.
6. `colab ssh -s <session> -- 'chmod +x ... && nohup ... </dev/null >/content/...log 2>&1 & sleep 2 && pgrep -af ...'` — background training so WebSocket drops cannot kill it.
7. Keep the VM from Colab's ~20-minute idle reaper by holding an attached `colab ssh -s <session> -- 'tail -n 50 -f /content/...log'` in the host terminal (avoid opening `scratchpad` tabs that allocate stray CPU sessions).

## 3. Agent Observation & Mandatory Shutdown (REST-Only)
Once the user confirms `"started"`, monitor using `colab sessions`, `colab usage`, `colab ls`, `colab download`, and `colab stop`:
- **Early Health Gate:** Verify startup log & Drive `metrics.jsonl` (param count, dtype, initial loss, finite `grad_norm`, `tok/s`, peak VRAM).
- **Progress Cadence:** Use `schedule` to report progress and ETA at the user's requested cadence (e.g., every 40 minutes), tightening checks near expected completion.
- **Immediate Shutdown:** Run `colab stop -s <session>` and confirm `colab sessions` (`No active sessions found on server.`) + `colab usage` (`Active assignments: 0`) immediately upon fatal error/NaN/abnormally low throughput, or as soon as completion and all Drive artifacts (`.pt` checkpoints, `metrics.jsonl`, `train.log`, status file) are verified.
