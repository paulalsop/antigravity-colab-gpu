import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps/app-with-deps";

interface HardwareItem {
  id: string;
  label: string;
  vram: string;
  kind: string;
  est_cu_per_hr: string;
  supports_high_mem: boolean;
  tier: string;
}

interface RuntimeItem {
  name: string;
  managed: boolean;
  endpoint: string;
  accelerator: string;
  variant: string;
  shape: string;
  status: string;
  kernel_id?: string | null;
  last_execution?: string[] | null;
}

interface PendingLogin {
  method: "loopback" | "remote";
  status: "pending" | "completed" | "error" | "expired";
  auth_url?: string | null;
  error?: string | null;
  instructions?: string;
}

interface DashboardState {
  auth: {
    authenticated: boolean;
    email?: string | null;
    name?: string | null;
    token_expiry?: string | null;
    pending_login?: PendingLogin | null;
  };
  usage?: {
    balance_cu: number;
    rate_cu_per_hr: number;
    assignments_count: number;
  } | null;
  usage_error?: string | null;
  runtimes: RuntimeItem[];
  hardware_catalog: HardwareItem[];
}

interface ExecOutput {
  session_name: string;
  accelerator: string;
  elapsed_ms: number;
  ok: boolean;
  stdout: string;
  stderr: string;
  result: string;
  errors: Array<{ ename: string; evalue: string; traceback?: string[] }>;
  saved_images: string[];
}

const DEFAULT_CATALOG: HardwareItem[] = [
  { id: "T4", label: "NVIDIA T4", vram: "16 GB", kind: "GPU", est_cu_per_hr: "~1.1", supports_high_mem: true, tier: "Standard" },
  { id: "L4", label: "NVIDIA L4", vram: "24 GB", kind: "GPU", est_cu_per_hr: "~1.7", supports_high_mem: false, tier: "Pro / Ultra" },
  { id: "A100", label: "NVIDIA A100", vram: "40 / 80 GB", kind: "GPU", est_cu_per_hr: "~5.4–8.5", supports_high_mem: true, tier: "Pro / Ultra" },
  { id: "G4", label: "RTX PRO 6000 (G4)", vram: "96 GB Blackwell", kind: "GPU", est_cu_per_hr: "~9.0–10.1", supports_high_mem: true, tier: "Pro+ / Ultra" },
  { id: "H100", label: "NVIDIA H100", vram: "80 GB", kind: "GPU", est_cu_per_hr: "~18.0+", supports_high_mem: true, tier: "Pro+ / Ultra" },
  { id: "V5E1", label: "Google TPU v5e-1", vram: "16 GB HBM", kind: "TPU", est_cu_per_hr: "~2.9", supports_high_mem: false, tier: "Pro / Ultra" },
  { id: "V6E1", label: "Google TPU v6e-1", vram: "32 GB HBM", kind: "TPU", est_cu_per_hr: "~4.1", supports_high_mem: false, tier: "Pro+ / Ultra" },
  { id: "CPU", label: "CPU Runtime", vram: "No GPU", kind: "CPU", est_cu_per_hr: "~0.1", supports_high_mem: true, tier: "All" },
];

const CODE_PRESETS: Record<string, string> = {
  nvidia: "!nvidia-smi",
  pytorch: `import torch\nprint("CUDA available:", torch.cuda.is_available())\nif torch.cuda.is_available():\n    print("Device:", torch.cuda.get_device_name(0))\n    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))`,
  sysinfo: "!free -h && df -h /content",
};

const app = new App({ name: "Colab GPU", version: "0.1.0" }, {});

let state: DashboardState = {
  auth: { authenticated: false, pending_login: null },
  usage: null,
  runtimes: [],
  hardware_catalog: DEFAULT_CATALOG,
};

let selectedAccelerator = "A100";
let selectedHighMem = false;
let sessionNameInput = "";
let selectedRuntimeName = "";
let codeInput = CODE_PRESETS.pytorch;
let execOutput: ExecOutput | null = null;
let showRemoteFallback = false;
let remoteCodeInput = "";
let busyAction: string | null = null;
let banner: { kind: "info" | "success" | "warning" | "danger"; text: string } | null = null;
let pollTimer: number | null = null;
let pollInFlight = false;
let hasInitializedData = false;

function esc(str: string | null | undefined): string {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function stopPolling(): void {
  if (pollTimer !== null) {
    window.clearTimeout(pollTimer);
    pollTimer = null;
  }
}

function schedulePoll(): void {
  stopPolling();
  if (state.auth.authenticated) return;
  const pending = state.auth.pending_login;
  if (!pending || pending.method !== "loopback" || pending.status !== "pending") return;

  pollTimer = window.setTimeout(async () => {
    if (pollInFlight || state.auth.authenticated) return;
    pollInFlight = true;
    try {
      const res = await app.callServerTool({ name: "app_poll_login", arguments: {} });
      const data = res.structuredContent as Partial<DashboardState> | undefined;
      if (data?.auth) {
        applySnapshot(data);
        if (data.auth.authenticated) {
          banner = { kind: "success", text: `登录成功：${data.auth.email || "Google 账号"}` };
          stopPolling();
          render();
          return;
        }
        if (data.auth.pending_login?.status === "error" || data.auth.pending_login?.status === "expired") {
          banner = { kind: "danger", text: data.auth.pending_login.error || "登录未完成，请重试。" };
          stopPolling();
          render();
          return;
        }
      }
    } catch {
      // Transient poll failure; retry next tick while pending.
    } finally {
      pollInFlight = false;
    }
    schedulePoll();
  }, 2000);
}

function applySnapshot(data: Partial<DashboardState> & { login?: PendingLogin; error?: string }): void {
  hasInitializedData = true;
  if (data.auth) {
    state.auth = data.auth;
  }
  if (data.login && !state.auth.authenticated) {
    state.auth.pending_login = data.login;
  }
  if ("usage" in data) {
    state.usage = data.usage ?? null;
  }
  if ("usage_error" in data) {
    state.usage_error = data.usage_error ?? null;
  }
  if (Array.isArray(data.runtimes)) {
    state.runtimes = data.runtimes;
    if (state.runtimes.length > 0 && !state.runtimes.some((r) => r.name === selectedRuntimeName)) {
      selectedRuntimeName = state.runtimes[0].name;
    } else if (state.runtimes.length === 0) {
      selectedRuntimeName = "";
    }
  }
  if (Array.isArray(data.hardware_catalog) && data.hardware_catalog.length > 0) {
    state.hardware_catalog = data.hardware_catalog;
  }
  if (state.auth.pending_login?.method === "remote") {
    showRemoteFallback = true;
  }
  if (!state.auth.authenticated && state.auth.pending_login?.method === "loopback" && state.auth.pending_login?.status === "pending") {
    schedulePoll();
  } else if (state.auth.authenticated) {
    stopPolling();
  }
}

async function openExternalUrl(url: string): Promise<void> {
  const caps = app.getHostCapabilities();
  if (caps?.openLinks) {
    try {
      const res = await app.openLink({ url });
      if (!res?.isError) return;
    } catch {
      // Fall through to copy notice.
    }
  }
  banner = { kind: "warning", text: "未能自动拉起浏览器，请复制下方链接在浏览器中打开登录。" };
  render();
}

async function handleStartLogin(method: "loopback" | "remote"): Promise<void> {
  if (busyAction) return;
  busyAction = method === "loopback" ? "login-loopback" : "login-remote";
  banner = null;
  render();
  try {
    const res = await app.callServerTool({
      name: "app_start_login",
      arguments: { method },
    });
    const data = res.structuredContent as { login?: PendingLogin; error?: string } | undefined;
    if (res.isError || !data?.login?.auth_url) {
      banner = { kind: "danger", text: data?.error || "生成 Google 登录链接失败。" };
      return;
    }
    state.auth.pending_login = data.login;
    if (data.login.method === "remote") {
      showRemoteFallback = true;
      banner = { kind: "info", text: "已生成远程授权链接，请在浏览器授权后粘贴授权码。" };
    } else {
      banner = { kind: "info", text: "正在浏览器打开 Google 登录页，点击「允许」后将自动完成登录…" };
      schedulePoll();
    }
    render();
    await openExternalUrl(data.login.auth_url);
  } catch (err) {
    banner = { kind: "danger", text: `发起登录出错：${String(err)}` };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleSubmitRemoteCode(): Promise<void> {
  const code = remoteCodeInput.trim();
  if (!code || busyAction) return;
  busyAction = "submit-code";
  banner = null;
  render();
  try {
    const res = await app.callServerTool({
      name: "app_submit_remote_code",
      arguments: { code },
    });
    const data = res.structuredContent as (Partial<DashboardState> & { error?: string }) | undefined;
    if (res.isError) {
      banner = { kind: "danger", text: data?.error || "授权码校验失败，请重新获取。" };
      return;
    }
    remoteCodeInput = "";
    showRemoteFallback = false;
    if (data) applySnapshot(data);
    banner = { kind: "success", text: `登录成功：${state.auth.email || "Google 账号"}` };
  } catch (err) {
    banner = { kind: "danger", text: `提交授权码失败：${String(err)}` };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleRefresh(): Promise<void> {
  if (busyAction) return;
  busyAction = "refresh";
  render();
  try {
    const res = await app.callServerTool({ name: "app_refresh", arguments: {} });
    const data = res.structuredContent as (Partial<DashboardState> & { error?: string }) | undefined;
    if (res.isError) {
      banner = { kind: "danger", text: data?.error || "刷新状态失败。" };
    } else if (data) {
      applySnapshot(data);
    }
  } catch (err) {
    banner = { kind: "danger", text: `刷新失败：${String(err)}` };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleLogout(): Promise<void> {
  if (busyAction) return;
  busyAction = "logout";
  stopPolling();
  render();
  try {
    const res = await app.callServerTool({ name: "app_logout", arguments: { clear_keyring: false } });
    const data = res.structuredContent as Partial<DashboardState> | undefined;
    execOutput = null;
    if (data) applySnapshot(data);
    banner = { kind: "info", text: "已退出当前插件的 Google Colab 登录。" };
  } catch (err) {
    banner = { kind: "danger", text: `退出失败：${String(err)}` };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleStartGpu(): Promise<void> {
  if (busyAction) return;
  busyAction = "start-gpu";
  banner = { kind: "info", text: `正在申请 ${selectedAccelerator} 实例（可能需要 10–30 秒）…` };
  render();
  try {
    const args: Record<string, unknown> = {
      accelerator: selectedAccelerator,
      high_mem: selectedHighMem,
      reuse_existing: true,
    };
    if (sessionNameInput.trim()) {
      args.session_name = sessionNameInput.trim();
    }
    const res = await app.callServerTool({ name: "colab_start_gpu", arguments: args });
    const data = res.structuredContent as { reused?: boolean; runtime?: RuntimeItem; note?: string; error?: string } | undefined;
    if (res.isError) {
      banner = { kind: "danger", text: data?.error || "启动 GPU 失败。" };
      return;
    }
    if (data?.runtime?.name) {
      selectedRuntimeName = data.runtime.name;
    }
    sessionNameInput = "";
    const verb = data?.reused ? "已复用现有实例" : "已启动新实例";
    banner = {
      kind: "success",
      text: `${verb}：${data?.runtime?.name || ""} (${data?.runtime?.accelerator || selectedAccelerator})${data?.note ? ` · ${data.note}` : ""}`,
    };
    const refreshRes = await app.callServerTool({ name: "app_refresh", arguments: {} });
    if (!refreshRes.isError && refreshRes.structuredContent) {
      applySnapshot(refreshRes.structuredContent as Partial<DashboardState>);
    }
  } catch (err) {
    banner = { kind: "danger", text: `启动失败：${String(err)}` };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleStopGpu(target?: { session_name?: string; endpoint?: string; stop_all?: boolean }): Promise<void> {
  if (busyAction) return;
  busyAction = target?.stop_all ? "stop-all" : `stop-${target?.endpoint || target?.session_name || "one"}`;
  banner = { kind: "info", text: "正在释放 GPU 实例并停止计费…" };
  render();
  try {
    const res = await app.callServerTool({
      name: "colab_stop_gpu",
      arguments: target || {},
    });
    const data = res.structuredContent as { stopped?: RuntimeItem[]; error?: string } | undefined;
    if (res.isError) {
      banner = { kind: "danger", text: data?.error || "释放实例失败。" };
      return;
    }
    const count = data?.stopped?.length ?? 0;
    banner = { kind: "success", text: `已释放 ${count} 个实例，停止消耗算力单元。` };
    const refreshRes = await app.callServerTool({ name: "app_refresh", arguments: {} });
    if (!refreshRes.isError && refreshRes.structuredContent) {
      applySnapshot(refreshRes.structuredContent as Partial<DashboardState>);
    }
  } catch (err) {
    banner = { kind: "danger", text: `停止失败：${String(err)}` };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleRestartKernel(sessionName: string): Promise<void> {
  if (busyAction) return;
  busyAction = `restart-${sessionName}`;
  banner = { kind: "info", text: `正在重启 ${sessionName} 的 Python 内核…` };
  render();
  try {
    const res = await app.callServerTool({
      name: "app_restart_kernel",
      arguments: { session_name: sessionName },
    });
    if (res.isError) {
      const data = res.structuredContent as { error?: string } | undefined;
      banner = { kind: "danger", text: data?.error || "重启内核失败。" };
    } else {
      banner = { kind: "success", text: `已重启 ${sessionName} 内核（显存已清空）。` };
    }
  } catch (err) {
    banner = { kind: "danger", text: `重启内核出错：${String(err)}` };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleExecuteCode(): Promise<void> {
  if (busyAction || !codeInput.trim()) return;
  if (!selectedRuntimeName) {
    banner = { kind: "warning", text: "请先启动一个 GPU 实例再执行代码。" };
    render();
    return;
  }
  busyAction = "exec";
  banner = null;
  render();
  try {
    const res = await app.callServerTool({
      name: "colab_execute",
      arguments: {
        code: codeInput,
        session_name: selectedRuntimeName,
        timeout: 180,
      },
    });
    const data = res.structuredContent as (ExecOutput & { error?: string }) | undefined;
    if (data && "stdout" in data) {
      execOutput = data;
      if (!data.ok) {
        banner = { kind: "warning", text: "代码执行返回异常，详情见下方输出。" };
      }
    } else {
      banner = { kind: "danger", text: data?.error || "执行失败。" };
    }
  } catch (err) {
    banner = { kind: "danger", text: `执行出错：${String(err)}` };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleAttachRuntimeContext(rt: RuntimeItem): Promise<void> {
  const caps = app.getHostCapabilities();
  if (!caps?.updateModelContext) return;
  try {
    await app.updateModelContext({
      content: [
        {
          type: "text",
          text:
            `Active Google Colab GPU runtime ready for MCP execution:\n` +
            `- session_name: ${rt.name}\n` +
            `- accelerator: ${rt.accelerator} (${rt.shape}, ${rt.variant})\n` +
            `- endpoint: ${rt.endpoint}\n` +
            `Use colab_execute(session_name="${rt.name}", code=...) to run workloads on this GPU, and call colab_stop_gpu when finished.`,
        },
      ],
    });
    banner = { kind: "success", text: `已将实例 [${rt.name}] 附加到下一条对话上下文。` };
  } catch (err) {
    banner = { kind: "danger", text: `附加上下文失败：${String(err)}` };
  }
  render();
}

function renderAuthView(): string {
  const pending = state.auth.pending_login;
  const authUrl = pending?.auth_url || "";
  const isWaitingLoopback = pending?.method === "loopback" && pending?.status === "pending" && Boolean(authUrl);
  const isRemotePending = pending?.method === "remote" && pending?.status === "pending" && Boolean(authUrl);

  return `
    <section class="card auth-card">
      <div class="auth-hero">
        <div class="auth-icon">⚡</div>
        <div>
          <h2>登录 Google AI Ultra / Colab</h2>
          <p class="muted">
            点击下方按钮将在系统浏览器打开 Google 官方 OAuth 授权页；授权完成后本地自动保存 Refresh Token，后续可直接在对话中调用 T4 / L4 / A100 / G4 (96GB) / H100 / TPU。
          </p>
        </div>
      </div>

      <div class="auth-actions">
        <button class="btn btn-primary btn-lg" data-action="login-loopback" ${busyAction ? "disabled" : ""}>
          ${busyAction === "login-loopback" ? "正在生成登录链接…" : "🌐 打开 Google 网页一键登录"}
        </button>
        ${
          isWaitingLoopback
            ? `<button class="btn btn-secondary" data-action="reopen-url" data-url="${esc(authUrl)}">重新打开登录页</button>`
            : ""
        }
      </div>

      ${
        isWaitingLoopback
          ? `
        <div class="pending-box">
          <div class="pending-head">
            <span class="pulse-dot"></span>
            <strong>等待浏览器授权回调中…</strong>
          </div>
          <p class="muted small">浏览器完成授权后此面板会自动刷新。如未自动弹出浏览器，请复制下方链接手动打开：</p>
          <div class="url-row">
            <input class="input mono small" type="text" readonly value="${esc(authUrl)}" id="auth-url-copy" />
            <button class="btn btn-ghost" data-action="copy-url">复制</button>
          </div>
        </div>
      `
          : ""
      }

      <div class="divider"></div>

      <details ${showRemoteFallback ? "open" : ""}>
        <summary class="muted small" style="cursor:pointer;">备用方案：本地回调受限时使用远程授权码模式</summary>
        <div class="remote-box">
          <div class="row-gap">
            <button class="btn btn-secondary" data-action="login-remote" ${busyAction ? "disabled" : ""}>
              ${busyAction === "login-remote" ? "正在生成…" : "1. 打开远程授权页获取授权码"}
            </button>
            ${
              isRemotePending
                ? `<button class="btn btn-ghost" data-action="copy-url">复制链接</button>`
                : ""
            }
          </div>
          ${
            isRemotePending
              ? `<input class="input mono small" type="text" readonly value="${esc(authUrl)}" id="auth-url-copy" />`
              : ""
          }
          <div class="row-gap">
            <input
              class="input mono"
              type="text"
              id="remote-code-input"
              placeholder="2. 粘贴 Google 页面显示的授权码…"
              value="${esc(remoteCodeInput)}"
            />
            <button class="btn btn-primary" data-action="submit-remote-code" ${busyAction ? "disabled" : ""}>
              ${busyAction === "submit-code" ? "校验中…" : "确认登录"}
            </button>
          </div>
        </div>
      </details>
    </section>
  `;
}

function renderDashboard(): string {
  const usage = state.usage;
  const burnActive = (usage?.rate_cu_per_hr ?? 0) > 0;
  const currentHw = state.hardware_catalog.find((h) => h.id === selectedAccelerator);
  const canAttachContext = Boolean(app.getHostCapabilities()?.updateModelContext);

  const metricsHtml = `
    <section class="metrics-grid">
      <div class="metric-card">
        <div class="metric-label">剩余算力单元 (CU)</div>
        <div class="metric-value">${usage ? `${usage.balance_cu.toFixed(2)}` : "—"}</div>
        <div class="metric-sub">${state.usage_error ? esc(state.usage_error) : "Colab Compute Units"}</div>
      </div>
      <div class="metric-card ${burnActive ? "metric-warn" : ""}">
        <div class="metric-label">当前消耗速率</div>
        <div class="metric-value">${usage ? `${usage.rate_cu_per_hr.toFixed(2)} /hr` : "—"}</div>
        <div class="metric-sub">${burnActive ? "正在计费，用完请及时释放" : "当前无消耗"}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">活跃实例</div>
        <div class="metric-value">${state.runtimes.length}</div>
        <div class="metric-sub">${usage ? `服务端登记 ${usage.assignments_count} 个` : "Active Runtimes"}</div>
      </div>
    </section>
  `;

  const hwButtons = state.hardware_catalog
    .map((hw) => {
      const active = hw.id === selectedAccelerator;
      return `
        <button
          class="hw-chip ${active ? "hw-chip-active" : ""}"
          data-action="select-hw"
          data-hw="${esc(hw.id)}"
          type="button"
        >
          <div class="hw-top">
            <span class="hw-id">${esc(hw.id)}</span>
            <span class="hw-rate">${esc(hw.est_cu_per_hr)} CU/h</span>
          </div>
          <div class="hw-vram">${esc(hw.vram)}</div>
        </button>
      `;
    })
    .join("");

  const launchHtml = `
    <section class="card">
      <div class="section-head">
        <h3>启动 / 复用云端加速器</h3>
        <span class="muted small">同型号已有实例时默认直接复用</span>
      </div>
      <div class="hw-grid">${hwButtons}</div>
      <div class="launch-bar">
        <input
          class="input"
          id="session-name-input"
          type="text"
          placeholder="实例名称（留空自动命名）"
          value="${esc(sessionNameInput)}"
        />
        <label class="checkbox-label ${currentHw && !currentHw.supports_high_mem ? "disabled-text" : ""}">
          <input
            type="checkbox"
            id="high-mem-checkbox"
            ${selectedHighMem && currentHw?.supports_high_mem ? "checked" : ""}
            ${currentHw && !currentHw.supports_high_mem ? "disabled" : ""}
          />
          <span>高内存 (High-RAM)</span>
        </label>
        <button class="btn btn-primary" data-action="start-gpu" ${busyAction ? "disabled" : ""}>
          ${busyAction === "start-gpu" ? "分配中…" : `启动 ${esc(selectedAccelerator)}`}
        </button>
      </div>
    </section>
  `;

  const runtimesList =
    state.runtimes.length === 0
      ? `<div class="empty-state muted">当前没有运行中的 Colab 实例。选择上方型号点击「启动」即可分配云端 GPU。</div>`
      : state.runtimes
          .map((rt) => {
            const isSel = rt.name === selectedRuntimeName;
            return `
              <div class="rt-row ${isSel ? "rt-row-selected" : ""}">
                <div class="rt-info">
                  <div class="rt-title">
                    <span class="badge badge-hw">${esc(rt.accelerator)}</span>
                    <strong>${esc(rt.name)}</strong>
                    <span class="badge badge-subtle">${esc(rt.shape)}</span>
                    <span class="badge ${rt.status.startsWith("BUSY") ? "badge-warn" : "badge-ok"}">${esc(rt.status)}</span>
                    ${!rt.managed ? `<span class="badge badge-subtle">外部会话</span>` : ""}
                  </div>
                  <div class="muted tiny mono">${esc(rt.endpoint)}</div>
                </div>
                <div class="rt-actions">
                  ${
                    !isSel
                      ? `<button class="btn btn-ghost btn-sm" data-action="select-rt" data-rt="${esc(rt.name)}">选中</button>`
                      : `<span class="selected-tag">当前目标</span>`
                  }
                  ${
                    canAttachContext
                      ? `<button class="btn btn-ghost btn-sm" data-action="attach-rt" data-rt="${esc(rt.name)}" title="将该 GPU 信息附到下一条对话消息">发给对话</button>`
                      : ""
                  }
                  <button class="btn btn-ghost btn-sm" data-action="restart-rt" data-rt="${esc(rt.name)}" ${busyAction ? "disabled" : ""}>重启内核</button>
                  <button class="btn btn-danger btn-sm" data-action="stop-rt" data-ep="${esc(rt.endpoint)}" data-rt="${esc(rt.name)}" ${busyAction ? "disabled" : ""}>停止释放</button>
                </div>
              </div>
            `;
          })
          .join("");

  const runtimesHtml = `
    <section class="card">
      <div class="section-head">
        <h3>活跃实例 (${state.runtimes.length})</h3>
        ${
          state.runtimes.length > 1
            ? `<button class="btn btn-danger btn-sm" data-action="stop-all" ${busyAction ? "disabled" : ""}>全部停止释放</button>`
            : ""
        }
      </div>
      <div class="rt-list">${runtimesList}</div>
    </section>
  `;

  const outputHtml = execOutput
    ? `
      <div class="exec-result">
        <div class="exec-meta">
          <span>目标：<strong>${esc(execOutput.session_name)}</strong> (${esc(execOutput.accelerator)})</span>
          <span>耗时：${execOutput.elapsed_ms} ms</span>
          <span class="badge ${execOutput.ok ? "badge-ok" : "badge-danger"}">${execOutput.ok ? "OK" : "ERROR"}</span>
        </div>
        ${execOutput.stdout ? `<pre class="code-out">${esc(execOutput.stdout)}</pre>` : ""}
        ${execOutput.result ? `<pre class="code-out code-out-result">${esc(execOutput.result)}</pre>` : ""}
        ${execOutput.stderr ? `<pre class="code-out code-out-err">${esc(execOutput.stderr)}</pre>` : ""}
        ${
          execOutput.errors?.length
            ? `<pre class="code-out code-out-err">${esc(
                execOutput.errors
                  .map((e) => (e.traceback?.length ? e.traceback.join("") : `${e.ename}: ${e.evalue}`))
                  .join("\n")
              )}</pre>`
            : ""
        }
        ${
          execOutput.saved_images?.length
            ? `<div class="muted tiny">已保存图像输出：${esc(execOutput.saved_images.join(", "))}</div>`
            : ""
        }
      </div>
    `
    : "";

  const consoleHtml = `
    <section class="card">
      <div class="section-head">
        <h3>快速 GPU 测试台 ${selectedRuntimeName ? `<span class="badge badge-subtle">${esc(selectedRuntimeName)}</span>` : ""}</h3>
        <div class="preset-group">
          <button class="btn btn-ghost btn-sm" data-action="preset" data-preset="nvidia">nvidia-smi</button>
          <button class="btn btn-ghost btn-sm" data-action="preset" data-preset="pytorch">PyTorch CUDA</button>
          <button class="btn btn-ghost btn-sm" data-action="preset" data-preset="sysinfo">内存/磁盘</button>
        </div>
      </div>
      <textarea
        class="code-editor mono"
        id="code-editor"
        rows="4"
        placeholder="输入 Python 代码或 !shell 命令…"
      >${esc(codeInput)}</textarea>
      <div class="console-footer">
        <span class="muted tiny">工作目录固定为 /content，内核状态跨次执行保留</span>
        <button class="btn btn-primary" data-action="run-code" ${busyAction || !selectedRuntimeName ? "disabled" : ""}>
          ${busyAction === "exec" ? "运行中…" : "▶ 在 GPU 上运行"}
        </button>
      </div>
      ${outputHtml}
    </section>
  `;

  return metricsHtml + launchHtml + runtimesHtml + consoleHtml;
}

function render(): void {
  const root = document.getElementById("root");
  if (!root) return;

  const authed = state.auth.authenticated;
  const bannerHtml = banner
    ? `<div class="banner banner-${banner.kind}"><span>${esc(banner.text)}</span><button class="banner-close" data-action="dismiss-banner">×</button></div>`
    : "";

  root.innerHTML = `
    <div class="shell">
      <header class="topbar">
        <div class="brand">
          <span class="brand-dot ${authed ? "dot-ok" : "dot-off"}"></span>
          <span class="brand-title">Colab GPU</span>
          <span class="brand-account muted small">${authed ? esc(state.auth.email || "已登录") : "未登录"}</span>
        </div>
        <div class="topbar-actions">
          <button class="btn btn-ghost btn-sm" data-action="refresh" ${busyAction ? "disabled" : ""}>
            ${busyAction === "refresh" ? "刷新中…" : "↻ 刷新"}
          </button>
          ${
            authed
              ? `<button class="btn btn-ghost btn-sm" data-action="logout" ${busyAction ? "disabled" : ""}>退出登录</button>`
              : ""
          }
        </div>
      </header>
      ${bannerHtml}
      <main class="content">
        ${!hasInitializedData ? `<div class="card muted">正在连接 Colab GPU 服务…</div>` : authed ? renderDashboard() : renderAuthView()}
      </main>
    </div>
  `;

  bindEvents(root);
}

function bindEvents(root: HTMLElement): void {
  const remoteInput = root.querySelector<HTMLInputElement>("#remote-code-input");
  if (remoteInput) {
    remoteInput.addEventListener("input", () => {
      remoteCodeInput = remoteInput.value;
    });
  }

  const sessInput = root.querySelector<HTMLInputElement>("#session-name-input");
  if (sessInput) {
    sessInput.addEventListener("input", () => {
      sessionNameInput = sessInput.value;
    });
  }

  const highMemBox = root.querySelector<HTMLInputElement>("#high-mem-checkbox");
  if (highMemBox) {
    highMemBox.addEventListener("change", () => {
      selectedHighMem = highMemBox.checked;
    });
  }

  const editor = root.querySelector<HTMLTextAreaElement>("#code-editor");
  if (editor) {
    editor.addEventListener("input", () => {
      codeInput = editor.value;
    });
  }

  root.querySelectorAll<HTMLElement>("[data-action]").forEach((el) => {
    el.addEventListener("click", async () => {
      const action = el.dataset.action;
      if (action === "dismiss-banner") {
        banner = null;
        render();
      } else if (action === "refresh") {
        await handleRefresh();
      } else if (action === "logout") {
        await handleLogout();
      } else if (action === "login-loopback") {
        await handleStartLogin("loopback");
      } else if (action === "login-remote") {
        await handleStartLogin("remote");
      } else if (action === "reopen-url") {
        const url = el.dataset.url;
        if (url) await openExternalUrl(url);
      } else if (action === "copy-url") {
        const inp = root.querySelector<HTMLInputElement>("#auth-url-copy");
        if (inp) {
          inp.select();
          try {
            await navigator.clipboard.writeText(inp.value);
            banner = { kind: "success", text: "登录链接已复制到剪贴板。" };
            render();
          } catch {
            document.execCommand("copy");
            banner = { kind: "info", text: "已选中链接，按 Cmd+C 复制。" };
            render();
          }
        }
      } else if (action === "submit-remote-code") {
        await handleSubmitRemoteCode();
      } else if (action === "select-hw") {
        const hw = el.dataset.hw;
        if (hw) {
          selectedAccelerator = hw;
          const info = state.hardware_catalog.find((h) => h.id === hw);
          if (info && !info.supports_high_mem) selectedHighMem = false;
          render();
        }
      } else if (action === "start-gpu") {
        await handleStartGpu();
      } else if (action === "select-rt") {
        if (el.dataset.rt) {
          selectedRuntimeName = el.dataset.rt;
          render();
        }
      } else if (action === "attach-rt") {
        const rt = state.runtimes.find((r) => r.name === el.dataset.rt);
        if (rt) await handleAttachRuntimeContext(rt);
      } else if (action === "restart-rt") {
        if (el.dataset.rt) await handleRestartKernel(el.dataset.rt);
      } else if (action === "stop-rt") {
        await handleStopGpu({ endpoint: el.dataset.ep, session_name: el.dataset.rt });
      } else if (action === "stop-all") {
        await handleStopGpu({ stop_all: true });
      } else if (action === "preset") {
        const key = el.dataset.preset;
        if (key && CODE_PRESETS[key]) {
          codeInput = CODE_PRESETS[key];
          render();
        }
      } else if (action === "run-code") {
        await handleExecuteCode();
      }
    });
  });
}

// Register handlers BEFORE connect() so no host notification is missed.
app.ontoolinput = () => {
  render();
};

app.ontoolresult = (result) => {
  const data = result.structuredContent as (Partial<DashboardState> & { login?: PendingLogin; error?: string }) | undefined;
  if (result.isError) {
    banner = { kind: "danger", text: data?.error || "工具返回错误。" };
    hasInitializedData = true;
  } else if (data) {
    applySnapshot(data);
  }
  render();
};

app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

async function boot(): Promise<void> {
  render();
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);

  // If opened directly without an initial tool result arriving quickly, pull fresh state.
  window.setTimeout(() => {
    if (!hasInitializedData && !busyAction) {
      void handleRefresh();
    }
  }, 450);
}

void boot();
