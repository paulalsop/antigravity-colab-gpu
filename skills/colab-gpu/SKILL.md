---
name: colab-gpu
description: >-
  Run Python, ML training, LLM inference gateways (vLLM + Claude Code), and shell
  workloads on Google Colab cloud GPUs/TPUs (T4, L4, A100, G4 RTX PRO 6000 96GB,
  H100, TPU v5e/v6e) through the colab-gpu MCP App plugin. Includes Compute Unit
  guardrails & auto-release watchdog, detached background jobs, auto-reconnect
  execution, secret redaction, and live GPU telemetry.
---

# Colab GPU Workflow (v0.2.0)

Use the MCP tools provided by the `colab-gpu` server (`colab-gpu_colab-gpu`):

## 1. Authentication (Browser OAuth Login)
- Before allocating hardware, call `colab_status` (or `open_colab_gpu` when the user wants the interactive panel).
- If `authenticated` is `false`, call `open_colab_gpu` or `colab_login` so the user gets the one-click **打开 Google 网页一键登录** button.
- Never ask the user to paste OAuth tokens or Cloudflare Tunnel tokens into chat when avoidable; users can save tunnel tokens directly in the panel's **LLM 网关** tab (stored mode `0600` in `${PLUGIN_DATA}`).

## 2. Picking Hardware, 503 Fallbacks & Web Auto-Adopt
- Supported accelerators: `T4` (16GB), `L4` (24GB), `A100` (40/80GB), `G4` (96GB RTX PRO 6000 Blackwell), `H100` (80GB), `V5E1`, `V6E1`, `CPU`.
- Keep `reuse_existing=True` (default) to save Compute Units.
- Pass `fallback_accelerators` (e.g. `["A100", "H100", "L4", "T4"]`) to automatically step down on upstream HTTP `503` / `412` capacity errors.
- If all CLI assignments return HTTP `503`, guide the user to click **🌐 网页开卡接管** in the panel (or connect in `https://colab.research.google.com`) — the plugin automatically adopts active web runtimes.

## 3. Code Execution, Detached Long Jobs & Telemetry
- `colab_execute` runs stateful Python / `!shell` commands in `/content` with **automatic proxy-token refresh & reconnect retry** and **default secret redaction** (`redact_secrets=True`).
- For long-running tasks (model downloads, training, vLLM, tunnels) that might exceed 3 minutes, ALWAYS use detached background jobs:
  - `colab_bg_start(command, name)` — launches in its own process group, returns `job_id` + PID immediately.
  - `colab_bg_status(job_id, tail=40)` — non-blocking status & log inspection (omit `job_id` to list all jobs).
  - `colab_bg_stop(job_id)` — cleanly kills that job's process group without disturbing the Jupyter kernel.
- Use `colab_telemetry` to check live `nvidia-smi` VRAM/utilization/temperature and running services.
- Use `colab_files` (`list`, `upload`, `download`, `delete`) with paths relative to `/` (e.g. `content/train.py`).

## 4. Two-Tier Release & Compute Unit Guardrails
- **Clear VRAM only (keep files & GPU)**: call `colab_restart_kernel`.
- **Stop billing completely**: call `colab_stop_gpu(cleanup_processes=True)` — automatically records a session bill (duration + CU spent).
- **Prevent runaway CU burn**: configure `colab_guardrails(action="configure", ...)`:
  - `min_balance_cu`: hard balance floor (e.g. `300`) — watchdog stops all GPUs once remaining CU drops to/below floor.
  - `max_spend_cu`: per-session budget cap.
  - `idle_timeout_minutes` or `auto_idle_by_tier=True` (`T4/L4=60m`, `A100/G4/H100=30m`; auto-renewed by live remote proxy requests!).
  - Use `colab_guardrails(action="extend", extend_minutes=30)` to add grace time.

## 5. One-Click vLLM + Claude Code / OpenAI Serving Gateway
- Configure a persistent Cloudflare Named Tunnel once via `colab_tunnel_config` (or privately in the panel UI).
- Call `colab_serve_llm(model_id, served_model_name="claude-opus-4-6")` to launch isolated `/content/vllm-venv` + `vllm serve` + Anthropic/OpenAI dual-protocol proxy (auto `max_tokens` clamping, `x-api-key` + `Bearer` auth) + saved Cloudflare Tunnel as detached background jobs.
