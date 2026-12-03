# Antigravity Colab GPU (`colab-gpu`)

An **Antigravity MCP App plugin** that connects your AI agent directly to **Google Colab** cloud GPUs and TPUs (`T4`, `L4`, `A100`, `G4 RTX PRO 6000 96GB`, `H100`, `TPU v5e-1`, `TPU v6e-1`, `CPU`) with **one-click browser OAuth login**, live Compute Units (CCU) monitoring, stateful Jupyter execution, and file sync.

Built on the [MCP Apps specification (SEP-1865)](https://github.com/modelcontextprotocol/ext-apps) and Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) runtime backend — works seamlessly with **Google AI Ultra** (1,000–2,000 monthly Colab Compute Units), **Colab Pro+**, **Colab Pro**, and **Pay-As-You-Go** accounts, with **no manual GCP project setup required**.

> **中文简介**：一款面向 Google Antigravity 的开源 **MCP App 插件**。支持在侧边栏/对话内**一键弹出 Google 网页完成 OAuth 登录**，实时查看 Google AI Ultra / Colab 剩余算力单元（CU）与每小时消耗速率，直接通过对话或可视化面板开关 T4 / L4 / A100 / G4 (96GB Blackwell) / H100 / TPU，远程执行 Python/Shell 代码并同步本地与云端文件。

---

## Features / 核心特性

- **One-Click Browser OAuth Login（一键网页登录）**: Click **Sign in** in the MCP App panel (or call `colab_login`) to launch Google's official OAuth page in your browser. A temporary `127.0.0.1` loopback listener captures the callback automatically and stores credentials locally (`0600` file permissions) — never exposing tokens to the LLM. Includes a **remote copy-paste auth code** fallback for restricted environments.
- **Interactive MCP App Dashboard（可视化控制面板）**: Renders inline in chat, in Antigravity's **Side Pane (`+` → Colab GPU)**, and in the **Left Sidebar** with full light/dark theme adaptation.
- **Live Compute Unit Telemetry（实时算力监控）**: Queries Google Colab's `/tun/m/ccu-info` endpoint for exact remaining Compute Units, real-time hourly burn rate, and active assignments (including external/orphaned sessions so you never accidentally burn idle CUs).
- **Full Accelerator Support（全型号硬件支持）**: Provision or reuse `T4`, `L4`, `A100`, `G4` (NVIDIA RTX PRO 6000 Blackwell 96 GB), `H100`, `V5E1`, `V6E1`, or `CPU` runtimes, with optional High-RAM mode.
- **Stateful Execution & File Sync（有状态执行与文件同步）**: Execute Python and `!shell` commands on the remote `/content` Jupyter kernel (automatically saving plot images locally) and transfer files via `list` / `upload` / `download` / `delete`.

---

## Quick Install / 快速安装

### Prerequisites

- **Python 3.12+** & [**uv**](https://docs.astral.sh/uv/getting-started/installation/) (`brew install uv` or `pip install uv`)
- **Antigravity** (auto-discovers plugins under `~/.gemini/config/plugins/`)
- *(Optional)* **Node.js 20+** — only required if you want to modify and rebuild `ui/src/app.ts` (a prebuilt `ui/dist/app.html` is included).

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

## Usage / 使用方法

1. Open **Colab GPU** from Antigravity's side pane **`+`** menu (or left sidebar), or ask your agent:
   > *"Open Colab GPU and help me sign in"* / *"打开 Colab GPU 面板并登录"*
2. Click **🌐 打开 Google 网页一键登录** and approve access in your browser.
3. Once signed in, control GPUs from either the panel or natural language in chat:
   - *"Check my remaining Colab Compute Units and active GPUs."*
   - *"Start an A100 (or G4 96GB) runtime, upload `train.py`, run it, download the checkpoint, and stop the GPU when done."*

---

## Available MCP Tools / 工具清单

### Model + App Tools

| Tool | Description |
| :--- | :--- |
| `open_colab_gpu` | Opens the interactive Colab GPU dashboard (side pane & global sidebar entrypoints). |
| `colab_login` | Starts browser OAuth login (`loopback` or `remote`) and renders the login card. |
| `colab_status` | Returns auth status, remaining Compute Units, hourly burn rate, and active runtimes. |
| `colab_start_gpu` | Starts or reuses a `T4`, `L4`, `A100`, `G4`, `H100`, `V5E1`, `V6E1`, or `CPU` runtime. |
| `colab_stop_gpu` | Immediately terminates and unassigns one or all runtimes to stop CU consumption. |
| `colab_execute` | Runs stateful Python / `!shell` code in `/content` and captures stdout, stderr, errors, and plot images. |
| `colab_files` | Lists, uploads, downloads, or deletes files in the remote runtime (paths relative to `/`, e.g. `content/train.py`). |

### App-Only Tools (`visibility: ["app"]`, hidden from LLM)

- `app_start_login`, `app_poll_login`, `app_submit_remote_code`, `app_logout`, `app_refresh`, `app_restart_kernel`

---

## Supported Accelerators / 支持硬件参考

| ID | Hardware | VRAM | Approx. Burn Rate |
| :--- | :--- | :--- | :--- |
| `T4` | NVIDIA Tesla T4 | 16 GB | ~1.0 – 1.3 CU/hr |
| `L4` | NVIDIA L4 | 24 GB | ~1.5 – 1.9 CU/hr |
| `A100` | NVIDIA A100 | 40 / 80 GB | ~5.4 – 8.9 CU/hr |
| `G4` | NVIDIA RTX PRO 6000 Blackwell | 96 GB | ~8.9 – 10.1 CU/hr |
| `H100` | NVIDIA H100 | 80 GB | ~18.0+ CU/hr |
| `V5E1` | Google TPU v5e-1 | 16 GB HBM | ~2.9 CU/hr |
| `V6E1` | Google TPU v6e-1 | 32 GB HBM | ~4.1 CU/hr |
| `CPU` | Standard / High-RAM CPU | — | ~0.1 CU/hr |

*(Actual availability and burn rates depend on your Google AI / Colab subscription tier and Google's live cluster load.)*

---

## Development / 二次开发

### Rebuild the UI bundle

```bash
cd ui
npm install
npm run build
```

For live UI iteration without restarting the server, set `COLAB_GPU_APP_HTML=/path/to/ui/dist/app.html`.

### Custom OAuth Client (Optional)

By default, authentication uses the official public OAuth desktop client bundled in `google-colab-cli`. To use your own Google Cloud Desktop OAuth client JSON instead, place it at `~/.colab-cli-oauth-config.json` or pass `--oauth_config=/path/to/oauth.json`.

---

## Security & Privacy / 安全说明

- OAuth tokens are stored locally in Antigravity's private plugin data directory (`${PLUGIN_DATA}/oauth_token.json`, mode `0600`) and optionally synced to your OS keyring.
- Auth tokens, proxy tokens, and remote auth codes are **never** included in tool responses sent to the model.
- The MCP App UI runs inside an isolated iframe under strict `default-src 'none'` CSP with zero external scripts or network calls.

---

## License

[MIT](./LICENSE)
