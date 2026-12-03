# Antigravity Colab GPU (`colab-gpu`)

An **Antigravity MCP App plugin** that connects your AI agent directly to **Google Colab** cloud GPUs and TPUs (`T4`, `L4`, `A100`, `G4 RTX PRO 6000 96GB`, `H100`, `TPU v5e-1`, `TPU v6e-1`, `CPU`) with **one-click browser OAuth login**, **Compute Unit guardrails & auto-release watchdog**, **auto-reconnect execution**, **detached background jobs**, **live GPU telemetry**, and a **one-click vLLM + Claude Code / OpenAI serving gateway**.

Built on the [MCP Apps specification (SEP-1865)](https://github.com/modelcontextprotocol/ext-apps) and Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) runtime backend — works seamlessly with **Google AI Ultra** (1,000–2,000 monthly Colab Compute Units), **Colab Pro+**, **Colab Pro**, and **Pay-As-You-Go** accounts, with **no manual GCP project setup required**.

> **中文简介**：一款面向 Google Antigravity 的开源 **MCP App 插件（v0.2.0）**。支持一键弹出 Google 网页完成 OAuth 登录，实时查看剩余算力单元（CU）与消耗速率，内置**防烧卡自动释放看门狗**（保底 CU 水位 / 单次预算熔断 / 闲置超时自动释放 + 账单记录）、**WebSocket 闪断自动重连自愈**、**独立后台长任务管理**、**输出敏感凭证自动脱敏**、**503 多卡顺延与网页开卡自动接管**、**实时显存与服务遥测**，以及**一键部署 vLLM + Claude Code / OpenAI 双兼容推理网关**。

---

## What's New in v0.2.0 / 核心特性

- **Compute Unit Guardrails & Auto-Release Watchdog（三层防烧卡自动释放）**:
  - **Balance Floor (`min_balance_cu`)**: Automatically stops & unassigns all GPUs when remaining Compute Units drop to or below your safety threshold (e.g. `300 CU`).
  - **Session Budget Cap (`max_spend_cu`)**: Automatically stops GPUs once CU spent in the current window reaches your cap.
  - **Idle Auto-Shutdown (`idle_timeout_minutes` / `auto_idle_by_tier`)**: Fixed or per-tier defaults (`T4/L4/CPU=60m`, `A100/G4/H100=30m`), automatically renewed by MCP activity **and** live remote LLM proxy requests (`/__colab_stats`). Includes a persistent billing banner with **`+30m Extend`** and **`Stop Now`** buttons, plus automatic **Session Billing History**.
  - **Two-Tier Release**: Cleanly separates **Clear VRAM (`colab_restart_kernel`)** (preserves `/content` & GPU) from **Full Release (`colab_stop_gpu`)** (optional remote process cleanup + stops billing).
- **Resilient Execution & Detached Long Jobs（断连自愈与后台长任务）**:
  - **Auto-Heal Reconnect**: Automatically refreshes expired proxy tokens via `list_assignments()` and retries once on transient WebSocket/network/401/404 disconnects in `colab_execute`, `colab_files`, and `colab_restart_kernel`.
  - **Detached Background Jobs**: `colab_bg_start`, `colab_bg_status`, `colab_bg_stop` run shell workloads in independent process groups so 60 GB model downloads, vLLM, or multi-hour training never hit MCP 3-minute timeouts.
  - **Automatic Secret Redaction**: `colab_execute` and `colab_bg_status` mask `cfat_*`, `sk-*`, `ya29.*`, `1//*`, `AIza*`, `gh*_*`, `hf_*`, `Bearer *`, JWTs, and secret env vars by default (`redact_secrets=True`).
- **503 Multi-GPU Fallback & Web Auto-Adopt（多卡顺延与网页开卡自动接管）**:
  - Pass `fallback_accelerators=["A100", "H100", "L4", "T4"]` to `colab_start_gpu` to automatically step down on upstream HTTP `503`/`412` errors.
  - Click **🌐 网页开卡接管** in the UI to open `colab.research.google.com` while the panel polls every 3 seconds and automatically attaches the moment your web runtime connects.
- **One-Click vLLM + Claude Code / OpenAI Gateway（一键大模型推理网关）**:
  - `colab_serve_llm` provisions isolated `/content/vllm-venv`, picks VRAM-aware `dtype`/`max_model_len`, deploys an Anthropic + OpenAI dual-protocol proxy (`x-api-key` & `Bearer` auth, single canonical model alias, automatic `max_tokens` clamping), and optionally starts a privately saved **Cloudflare Named Tunnel** (`0600` storage in `${PLUGIN_DATA}`).
- **Live GPU Telemetry & Tabbed Dashboard（实时硬件遥测与四标签面板）**:
  - Live `nvidia-smi` GPU model, VRAM bar, utilization %, temperature °C, running services (`vLLM :8000`, `Claude Proxy :8001`, `Cloudflare Tunnel`), and pre-launch runtime hour estimates.

---

## Quick Install / 快速安装

### Prerequisites

- **Python 3.12+** & [**uv**](https://docs.astral.sh/uv/getting-started/installation/) (`brew install uv` or `pip install uv`)
- **Antigravity** (auto-discovers plugins under `~/.gemini/config/plugins/`)
- *(Optional)* **Node.js 20+** — only required if you modify and rebuild `ui/src/*.ts` (a prebuilt `ui/dist/app.html` is included).

### Option A: One-command install (Recommended)

```bash
git clone https://github.com/paulalsop/antigravity-colab-gpu.git
cd antigravity-colab-gpu
./install.sh
```

### Option B: Direct clone into Antigravity plugins directory

```bash
git clone https://github.com/paulalsop/antigravity-colab-gpu.git ~/.gemini/config/plugins/colab-gpu
```

*(On first start, `bin/colab-gpu-server` automatically falls back to `uv run` if `server/.venv` hasn't been created yet.)*

---

## Available MCP Tools / 工具清单

### Model + App Tools

| Tool | Description |
| :--- | :--- |
| `open_colab_gpu` | Opens the tabbed Colab GPU dashboard (side pane & global sidebar entrypoints). |
| `colab_login` | Starts browser OAuth login (`loopback` or `remote`) and renders the login card. |
| `colab_status` | Returns auth status, remaining CUs, burn rate, active guardrails, tunnel summary, and runtimes. |
| `colab_start_gpu` | Starts or reuses a GPU/TPU/CPU runtime with optional `fallback_accelerators` chain. |
| `colab_stop_gpu` | Stops & unassigns one or all runtimes (optional process cleanup) and records a session bill. |
| `colab_restart_kernel` | Lightweight VRAM release: restarts Jupyter kernel while preserving `/content` and GPU. |
| `colab_execute` | Runs stateful Python/`!shell` in `/content` with auto-reconnect retry & secret redaction. |
| `colab_files` | Lists, uploads, downloads, or deletes files (`content/...`) with auto-reconnect retry. |
| `colab_bg_start` | Launches a detached background shell job in its own process group (`job_id`, PID, log path). |
| `colab_bg_status` | Lists all background jobs or inspects a single job's status and redacted log tail. |
| `colab_bg_stop` | Cleanly terminates a background job's process group without touching the Jupyter kernel. |
| `colab_guardrails` | Views/configures CU balance floor, budget cap, idle auto-shutdown, or extends idle grace time. |
| `colab_telemetry` | Queries live `nvidia-smi` VRAM/util/temp, detected services, proxy stats, and bg job counts. |
| `colab_serve_llm` | One-click vLLM + Anthropic/OpenAI proxy + optional saved Cloudflare Named Tunnel gateway. |
| `colab_tunnel_config` | Checks, saves, or clears a private Cloudflare Named Tunnel hostname + token (`0600`). |

### App-Only Tools (`visibility: ["app"]`, hidden from LLM)

- `app_start_login`, `app_poll_login`, `app_submit_remote_code`, `app_logout`, `app_refresh`, `app_restart_kernel`, `app_save_tunnel_config`, `app_clear_tunnel_config`, `app_update_guardrails`, `app_extend_idle`

---

## Supported Accelerators / 支持硬件参考

| ID | Hardware | VRAM | Approx. Burn Rate | Auto-Tier Idle Default |
| :--- | :--- | :--- | :--- | :--- |
| `T4` | NVIDIA Tesla T4 | 16 GB | ~1.0 – 1.3 CU/hr | 60 min |
| `L4` | NVIDIA L4 | 24 GB | ~1.5 – 1.9 CU/hr | 60 min |
| `A100` | NVIDIA A100 | 40 / 80 GB | ~5.4 – 13.1 CU/hr | 30 min |
| `G4` | NVIDIA RTX PRO 6000 Blackwell | 96 GB | ~9.0 – 10.1 CU/hr | 30 min |
| `H100` | NVIDIA H100 | 80 GB | ~18.0+ CU/hr | 30 min |
| `V5E1` | Google TPU v5e-1 | 16 GB HBM | ~2.9 CU/hr | 60 min |
| `V6E1` | Google TPU v6e-1 | 32 GB HBM | ~4.1 CU/hr | 30 min |
| `CPU` | Standard / High-RAM CPU | — | ~0.1 CU/hr | 60 min |

---

## Development & Testing / 二次开发与测试

```bash
# Rebuild single-file MCP App UI bundle
cd ui && npm install && npm run build

# Run offline & stdio MCP server test suite
uv run --project server python -m unittest discover -s server/tests -v
```

---

## Security & Privacy / 安全说明

- OAuth tokens (`oauth_token.json`), guardrail configs (`guardrails.json`), billing logs (`billing_history.json`), and Cloudflare Named Tunnel tokens (`tunnel_config.json`) are stored locally in `${PLUGIN_DATA}` with strict `0600` file permissions.
- Tunnel tokens entered via the UI's **LLM 网关** tab call an `app`-only MCP tool (`app_save_tunnel_config`) and **never** enter LLM chat history; on remote Colab runtimes they are passed via `TUNNEL_TOKEN` env var (never CLI args or stdout).
- `colab_execute` and `colab_bg_status` automatically redact common API keys and OAuth tokens before returning text to the model.
- The MCP App UI runs inside an isolated iframe under strict `default-src 'none'` CSP with zero external scripts or network calls.

---

## License

[MIT](./LICENSE)
