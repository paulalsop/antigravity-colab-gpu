---
name: colab-gpu
description: >-
  Run Python, ML training, inference, and shell workloads on Google Colab cloud
  GPUs/TPUs (T4, L4, A100, G4 RTX PRO 6000 96GB, H100, TPU v5e/v6e) through the
  colab-gpu MCP App plugin. Use whenever the user wants to log in to Colab,
  check Compute Units, start/stop a cloud GPU, execute code remotely, or sync
  files with Colab.
---

# Colab GPU Workflow

Use the MCP tools provided by the `colab-gpu` server (`colab-gpu_colab-gpu`):

## 1. Authentication (Browser OAuth Login)
- Before allocating hardware, call `colab_status` (or `open_colab_gpu` when the user wants to see the dashboard).
- If `authenticated` is `false`, call `open_colab_gpu` (or `colab_login`) so the user gets the interactive MCP App panel with the one-click **打开 Google 网页一键登录** button (or direct HTTPS OAuth link in chat).
- Never ask the user to paste OAuth tokens or secrets into chat; the loopback web login saves credentials directly to private plugin storage (`0600`).

## 2. Picking and Reusing Hardware
- Supported accelerators:
  - `T4` (16 GB VRAM, ~1.1 CU/hr) — lightweight tests & debugging
  - `L4` (24 GB VRAM, ~1.7 CU/hr) — great price/performance for inference & small fine-tunes
  - `A100` (40 / 80 GB VRAM, ~5.4–8.5 CU/hr) — heavy training & large models
  - `G4` (NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM, ~9–10 CU/hr, Pro+/Ultra) — huge VRAM for unquantized LLMs & rendering
  - `H100` (80 GB VRAM, ~18+ CU/hr, Pro+/Ultra) — peak training throughput
  - `V5E1` / `V6E1` — Google TPUs
  - `CPU` — CPU-only runtime
- Always keep `reuse_existing=True` (default) when calling `colab_start_gpu` unless the user explicitly asks for a second parallel runtime.
- If Colab returns HTTP `412` (capacity or too many assignments) or `400` (entitlement/quota), report the exact error and offer an alternative accelerator (e.g., `G4`, `A100`, or `L4`) or stopping an idle runtime.

## 3. Running Code and Syncing Files
- Use `colab_execute` for stateful Python or IPython shell commands (`!nvidia-smi`, `!pip install ...`). Working directory defaults to `/content`.
- Use `colab_files` (`list`, `upload`, `download`, `delete`) to transfer local scripts, configs, or output artifacts. Paths are relative to the container root `/`, so prefix with `content/` (e.g., `content/train.py`) to target Colab's `/content` working directory.
- Remember long tasks: pass an appropriate idle `timeout` (in seconds) when training or downloading large model weights.

## 4. Preventing Idle Compute Unit Burn
- Idle Colab runtimes keep consuming Compute Units every hour.
- Once a requested GPU job finishes (and outputs are downloaded if needed), either call `colab_stop_gpu` directly if the user requested a one-off run, or explicitly remind the user that the GPU is still running and offer to stop it.
