import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from "@modelcontextprotocol/ext-apps/app-with-deps";
import {
  esc,
  renderAuthView,
  renderBillingStrip,
  renderGuardrailsTab,
  renderJobsTab,
  renderRuntimesTab,
  renderServingTab,
  renderWebAdoptBar,
  type TabId,
  type UiViewState,
} from "./renderers";
import type {
  BgJobItem,
  DashboardState,
  ExecOutput,
  HardwareItem,
  PendingLogin,
  RuntimeItem,
  ServeResult,
  TelemetryData,
} from "./types";

const DEFAULT_CATALOG: HardwareItem[] = [
  { id: "T4", label: "NVIDIA T4", vram: "16 GB", kind: "GPU", est_cu_per_hr: "~1.1", est_cu_num: 1.1, supports_high_mem: true, tier: "Standard" },
  { id: "L4", label: "NVIDIA L4", vram: "24 GB", kind: "GPU", est_cu_per_hr: "~1.7", est_cu_num: 1.7, supports_high_mem: false, tier: "Pro / Ultra" },
  { id: "A100", label: "NVIDIA A100", vram: "40 / 80 GB", kind: "GPU", est_cu_per_hr: "~5.4 – 13.1", est_cu_num: 8.5, supports_high_mem: true, tier: "Pro / Ultra" },
  { id: "G4", label: "RTX PRO 6000 (G4)", vram: "96 GB Blackwell", kind: "GPU", est_cu_per_hr: "~9.0 – 10.1", est_cu_num: 9.5, supports_high_mem: true, tier: "Pro+ / Ultra" },
  { id: "H100", label: "NVIDIA H100", vram: "80 GB", kind: "GPU", est_cu_per_hr: "~18.0+", est_cu_num: 18.0, supports_high_mem: true, tier: "Pro+ / Ultra" },
  { id: "V5E1", label: "Google TPU v5e-1", vram: "16 GB HBM", kind: "TPU", est_cu_per_hr: "~2.9", est_cu_num: 2.9, supports_high_mem: false, tier: "Pro / Ultra" },
  { id: "V6E1", label: "Google TPU v6e-1", vram: "32 GB HBM", kind: "TPU", est_cu_per_hr: "~4.1", est_cu_num: 4.1, supports_high_mem: false, tier: "Pro+ / Ultra" },
  { id: "CPU", label: "CPU Runtime", vram: "No GPU", kind: "CPU", est_cu_per_hr: "~0.1", est_cu_num: 0.1, supports_high_mem: true, tier: "All" },
];

const CODE_PRESETS: Record<string, string> = {
  nvidia: "!nvidia-smi",
  pytorch: `import torch\nprint("CUDA available:", torch.cuda.is_available())\nif torch.cuda.is_available():\n    print("Device:", torch.cuda.get_device_name(0))\n    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))`,
  sysinfo: "!free -h && df -h /content",
};

const app = new App({ name: "Colab GPU", version: "0.2.0" }, {});

const view: UiViewState = {
  state: {
    auth: { authenticated: false, pending_login: null },
    usage: null,
    runtimes: [],
    hardware_catalog: DEFAULT_CATALOG,
    guardrails: null,
    tunnel: null,
    colab_web_url: "https://colab.research.google.com",
  },
  activeTab: "runtimes",
  selectedAccelerator: "A100",
  selectedHighMem: false,
  fallbackChainInput: "",
  sessionNameInput: "",
  selectedRuntimeName: "",
  codeInput: CODE_PRESETS.pytorch,
  execOutput: null,
  showRemoteFallback: false,
  remoteCodeInput: "",
  busyAction: null,
  canAttachContext: false,
  webAdoptActive: false,
  webAdoptSeconds: 0,
  telemetryByRuntime: {},
  bgJobs: [],
  bgSelectedJob: null,
  bgCmdInput: "",
  bgNameInput: "",
  tunnelHostInput: "",
  tunnelTokenInput: "",
  serveModelInput: "",
  serveAliasInput: "claude-opus-4-6",
  serveMaxLenInput: "",
  serveDtypeInput: "auto",
  serveUseTunnel: true,
  serveResult: null,
  guardMinBalInput: "",
  guardMaxSpendInput: "",
  guardIdleMinInput: "0",
  guardAutoTier: false,
  guardIntervalInput: "60",
};

let banner: { kind: "info" | "success" | "warning" | "danger"; text: string; actionWebAdopt?: boolean } | null = null;
let pollTimer: number | null = null;
let pollInFlight = false;
let webAdoptTimer: number | null = null;
let webAdoptTickTimer: number | null = null;
let webAdoptKnownEndpoints = new Set<string>();
let hasInitializedData = false;
let guardFormSynced = false;

function stopPolling(): void {
  if (pollTimer !== null) {
    window.clearTimeout(pollTimer);
    pollTimer = null;
  }
}

function stopWebAdopt(): void {
  view.webAdoptActive = false;
  view.webAdoptSeconds = 0;
  if (webAdoptTimer !== null) {
    window.clearTimeout(webAdoptTimer);
    webAdoptTimer = null;
  }
  if (webAdoptTickTimer !== null) {
    window.clearInterval(webAdoptTickTimer);
    webAdoptTickTimer = null;
  }
}

function syncGuardFormFromState(force = false): void {
  const cfg = view.state.guardrails?.config;
  if (!cfg) return;
  if (!guardFormSynced || force) {
    view.guardMinBalInput = cfg.min_balance_cu != null ? String(cfg.min_balance_cu) : "";
    view.guardMaxSpendInput = cfg.max_spend_cu != null ? String(cfg.max_spend_cu) : "";
    view.guardIdleMinInput = String(cfg.idle_timeout_minutes ?? 0);
    view.guardAutoTier = Boolean(cfg.auto_idle_by_tier);
    view.guardIntervalInput = String(cfg.check_interval_seconds ?? 60);
    guardFormSynced = true;
  }
}

function schedulePoll(): void {
  stopPolling();
  if (view.state.auth.authenticated) return;
  const pending = view.state.auth.pending_login;
  if (!pending || pending.method !== "loopback" || pending.status !== "pending") return;

  pollTimer = window.setTimeout(async () => {
    if (pollInFlight || view.state.auth.authenticated) return;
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
      // Transient poll error; retry next tick.
    } finally {
      pollInFlight = false;
    }
    schedulePoll();
  }, 2000);
}

function scheduleWebAdoptPoll(): void {
  if (!view.webAdoptActive) return;
  webAdoptTimer = window.setTimeout(async () => {
    if (!view.webAdoptActive) return;
    try {
      const res = await app.callServerTool({ name: "app_refresh", arguments: {} });
      const data = res.structuredContent as Partial<DashboardState> | undefined;
      if (!res.isError && data) {
        applySnapshot(data);
        const newcomer = view.state.runtimes.find((r) => !webAdoptKnownEndpoints.has(r.endpoint));
        if (newcomer) {
          stopWebAdopt();
          view.selectedRuntimeName = newcomer.name;
          banner = {
            kind: "success",
            text: `🎉 已自动接管网页新开实例 [${newcomer.name}] (${newcomer.accelerator} · ${newcomer.shape})！`,
          };
          render();
          void handleProbeTelemetry(newcomer.name);
          return;
        }
      }
    } catch {
      // Retry next tick.
    }
    if (view.webAdoptActive) {
      scheduleWebAdoptPoll();
    }
  }, 3000);
}

function applySnapshot(data: Partial<DashboardState> & { login?: PendingLogin; error?: string }): void {
  hasInitializedData = true;
  if (data.auth) view.state.auth = data.auth;
  if (data.login && !view.state.auth.authenticated) {
    view.state.auth.pending_login = data.login;
  }
  if ("usage" in data) view.state.usage = data.usage ?? null;
  if ("usage_error" in data) view.state.usage_error = data.usage_error ?? null;
  if ("guardrails" in data && data.guardrails) {
    view.state.guardrails = data.guardrails;
    syncGuardFormFromState(false);
  }
  if ("tunnel" in data && data.tunnel) {
    view.state.tunnel = data.tunnel;
    if (data.tunnel.hostname && !view.tunnelHostInput) {
      view.tunnelHostInput = data.tunnel.hostname;
    }
  }
  if (data.colab_web_url) view.state.colab_web_url = data.colab_web_url;
  if (Array.isArray(data.runtimes)) {
    view.state.runtimes = data.runtimes;
    if (view.state.runtimes.length > 0 && !view.state.runtimes.some((r) => r.name === view.selectedRuntimeName)) {
      view.selectedRuntimeName = view.state.runtimes[0].name;
    } else if (view.state.runtimes.length === 0) {
      view.selectedRuntimeName = "";
    }
  }
  if (Array.isArray(data.hardware_catalog) && data.hardware_catalog.length > 0) {
    view.state.hardware_catalog = data.hardware_catalog;
  }
  if (view.state.auth.pending_login?.method === "remote") {
    view.showRemoteFallback = true;
  }
  if (!view.state.auth.authenticated && view.state.auth.pending_login?.method === "loopback" && view.state.auth.pending_login?.status === "pending") {
    schedulePoll();
  } else if (view.state.auth.authenticated) {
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
      // Fall through to notice.
    }
  }
  banner = { kind: "warning", text: `未能自动打开浏览器，请手动访问：${url}` };
  render();
}

async function handleStartWebAdopt(): Promise<void> {
  webAdoptKnownEndpoints = new Set(view.state.runtimes.map((r) => r.endpoint));
  stopWebAdopt();
  view.webAdoptActive = true;
  view.webAdoptSeconds = 0;
  banner = { kind: "info", text: "正在打开 Google Colab 网页，连接 GPU 后本面板将每 3 秒自动探测并接管…" };
  render();
  webAdoptTickTimer = window.setInterval(() => {
    if (!view.webAdoptActive) return;
    view.webAdoptSeconds += 1;
    render();
  }, 1000);
  await openExternalUrl(view.state.colab_web_url || "https://colab.research.google.com");
  scheduleWebAdoptPoll();
}

async function handleStartLogin(method: "loopback" | "remote"): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = method === "loopback" ? "login-loopback" : "login-remote";
  banner = null;
  render();
  try {
    const res = await app.callServerTool({ name: "app_start_login", arguments: { method } });
    const data = res.structuredContent as { login?: PendingLogin; error?: string } | undefined;
    if (res.isError || !data?.login?.auth_url) {
      banner = { kind: "danger", text: data?.error || "生成 Google 登录链接失败。" };
      return;
    }
    view.state.auth.pending_login = data.login;
    if (data.login.method === "remote") {
      view.showRemoteFallback = true;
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
    view.busyAction = null;
    render();
  }
}

async function handleSubmitRemoteCode(): Promise<void> {
  const code = view.remoteCodeInput.trim();
  if (!code || view.busyAction) return;
  view.busyAction = "submit-code";
  banner = null;
  render();
  try {
    const res = await app.callServerTool({ name: "app_submit_remote_code", arguments: { code } });
    const data = res.structuredContent as (Partial<DashboardState> & { error?: string }) | undefined;
    if (res.isError) {
      banner = { kind: "danger", text: data?.error || "授权码校验失败，请重新获取。" };
      return;
    }
    view.remoteCodeInput = "";
    view.showRemoteFallback = false;
    if (data) applySnapshot(data);
    banner = { kind: "success", text: `登录成功：${view.state.auth.email || "Google 账号"}` };
  } catch (err) {
    banner = { kind: "danger", text: `提交授权码失败：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleRefresh(): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = "refresh";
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
    view.busyAction = null;
    render();
  }
}

async function handleLogout(): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = "logout";
  stopPolling();
  stopWebAdopt();
  render();
  try {
    const res = await app.callServerTool({ name: "app_logout", arguments: { clear_keyring: false } });
    const data = res.structuredContent as Partial<DashboardState> | undefined;
    view.execOutput = null;
    view.telemetryByRuntime = {};
    if (data) applySnapshot(data);
    banner = { kind: "info", text: "已退出当前插件的 Google Colab 登录。" };
  } catch (err) {
    banner = { kind: "danger", text: `退出失败：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleStartGpu(): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = "start-gpu";
  const fallbacks = view.fallbackChainInput
    .split(/[,\s]+/)
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);
  banner = {
    kind: "info",
    text: `正在申请 ${view.selectedAccelerator}${fallbacks.length ? `（顺延：${fallbacks.join(" → ")}）` : ""}…`,
  };
  render();
  try {
    const args: Record<string, unknown> = {
      accelerator: view.selectedAccelerator,
      high_mem: view.selectedHighMem,
      reuse_existing: true,
    };
    if (view.sessionNameInput.trim()) args.session_name = view.sessionNameInput.trim();
    if (fallbacks.length) args.fallback_accelerators = fallbacks;

    const res = await app.callServerTool({ name: "colab_start_gpu", arguments: args });
    const data = res.structuredContent as {
      reused?: boolean;
      runtime?: RuntimeItem;
      note?: string;
      error?: string;
      can_web_adopt?: boolean;
    } | undefined;
    if (res.isError) {
      banner = {
        kind: "danger",
        text: data?.error || "启动 GPU 失败。",
        actionWebAdopt: Boolean(data?.can_web_adopt),
      };
      return;
    }
    if (data?.runtime?.name) view.selectedRuntimeName = data.runtime.name;
    view.sessionNameInput = "";
    const verb = data?.reused ? "已复用现有实例" : "已启动新实例";
    banner = {
      kind: "success",
      text: `${verb}：${data?.runtime?.name || ""} (${data?.runtime?.accelerator || view.selectedAccelerator})${data?.note ? ` · ${data.note}` : ""}`,
    };
    const refreshRes = await app.callServerTool({ name: "app_refresh", arguments: {} });
    if (!refreshRes.isError && refreshRes.structuredContent) {
      applySnapshot(refreshRes.structuredContent as Partial<DashboardState>);
    }
  } catch (err) {
    banner = { kind: "danger", text: `启动失败：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleStopGpu(target?: { session_name?: string; endpoint?: string; stop_all?: boolean }): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = target?.stop_all ? "stop-all" : `stop-${target?.endpoint || target?.session_name || "one"}`;
  banner = { kind: "info", text: "正在清理并释放 GPU 实例、停止计费…" };
  render();
  try {
    const res = await app.callServerTool({
      name: "colab_stop_gpu",
      arguments: { ...(target || {}), cleanup_processes: true },
    });
    const data = res.structuredContent as {
      stopped?: RuntimeItem[];
      bills?: Array<{ name: string; spent_cu: number | null }>;
      error?: string;
    } | undefined;
    if (res.isError) {
      banner = { kind: "danger", text: data?.error || "释放实例失败。" };
      return;
    }
    const count = data?.stopped?.length ?? 0;
    const spentNote = data?.bills?.[0]?.spent_cu != null ? `（本次消耗约 ${data.bills[0].spent_cu.toFixed(2)} CU）` : "";
    banner = { kind: "success", text: `已释放 ${count} 个实例并停止计费${spentNote}，账单已记入历史。` };
    const refreshRes = await app.callServerTool({ name: "app_refresh", arguments: {} });
    if (!refreshRes.isError && refreshRes.structuredContent) {
      applySnapshot(refreshRes.structuredContent as Partial<DashboardState>);
    }
  } catch (err) {
    banner = { kind: "danger", text: `停止失败：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleRestartKernel(sessionName: string): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = `restart-${sessionName}`;
  banner = { kind: "info", text: `正在重启 ${sessionName} 内核以清空显存（保留硬盘与 GPU）…` };
  render();
  try {
    const res = await app.callServerTool({ name: "colab_restart_kernel", arguments: { session_name: sessionName } });
    if (res.isError) {
      const data = res.structuredContent as { error?: string } | undefined;
      banner = { kind: "danger", text: data?.error || "清空显存失败。" };
    } else {
      banner = { kind: "success", text: `已重启 ${sessionName} 内核，显存已释放（/content 文件保留）。` };
    }
  } catch (err) {
    banner = { kind: "danger", text: `重启内核出错：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleProbeTelemetry(sessionName: string): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = `tele-${sessionName}`;
  render();
  try {
    const res = await app.callServerTool({ name: "colab_telemetry", arguments: { session_name: sessionName } });
    const data = res.structuredContent as (TelemetryData & { error?: string }) | undefined;
    if (res.isError || !data) {
      banner = { kind: "warning", text: data?.error || "探测 GPU 遥测失败。" };
    } else {
      view.telemetryByRuntime[sessionName] = data;
    }
  } catch (err) {
    banner = { kind: "warning", text: `探测遥测出错：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleExecuteCode(): Promise<void> {
  if (view.busyAction || !view.codeInput.trim()) return;
  if (!view.selectedRuntimeName) {
    banner = { kind: "warning", text: "请先启动或接管一个 GPU 实例再执行代码。" };
    render();
    return;
  }
  view.busyAction = "exec";
  banner = null;
  render();
  try {
    const res = await app.callServerTool({
      name: "colab_execute",
      arguments: { code: view.codeInput, session_name: view.selectedRuntimeName, timeout: 180, redact_secrets: true },
    });
    const data = res.structuredContent as (ExecOutput & { error?: string }) | undefined;
    if (data && "stdout" in data) {
      view.execOutput = data;
      if (!data.ok) banner = { kind: "warning", text: "代码执行返回异常，详情见下方输出。" };
    } else {
      banner = { kind: "danger", text: data?.error || "执行失败。" };
    }
  } catch (err) {
    banner = { kind: "danger", text: `执行出错：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleBgRefresh(): Promise<void> {
  if (view.busyAction || !view.selectedRuntimeName) return;
  view.busyAction = "bg-refresh";
  render();
  try {
    const res = await app.callServerTool({
      name: "colab_bg_status",
      arguments: { session_name: view.selectedRuntimeName },
    });
    const data = res.structuredContent as { jobs?: BgJobItem[]; error?: string } | undefined;
    if (res.isError) {
      banner = { kind: "danger", text: data?.error || "读取后台任务列表失败。" };
    } else {
      view.bgJobs = data?.jobs || [];
    }
  } catch (err) {
    banner = { kind: "danger", text: `读取后台任务失败：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleBgStart(): Promise<void> {
  if (view.busyAction || !view.selectedRuntimeName || !view.bgCmdInput.trim()) return;
  view.busyAction = "bg-start";
  render();
  try {
    const res = await app.callServerTool({
      name: "colab_bg_start",
      arguments: {
        command: view.bgCmdInput.trim(),
        name: view.bgNameInput.trim() || undefined,
        session_name: view.selectedRuntimeName,
      },
    });
    const data = res.structuredContent as { job?: BgJobItem; error?: string } | undefined;
    if (res.isError || !data?.job) {
      banner = { kind: "danger", text: data?.error || "启动后台任务失败。" };
      return;
    }
    view.bgCmdInput = "";
    view.bgNameInput = "";
    banner = { kind: "success", text: `后台任务 [${data.job.job_id}] 已启动（PID ${data.job.pid}）。` };
    view.busyAction = null;
    await handleBgRefresh();
  } catch (err) {
    banner = { kind: "danger", text: `启动后台任务出错：${String(err)}` };
    view.busyAction = null;
    render();
  }
}

async function handleBgLogs(jobId: string): Promise<void> {
  if (view.busyAction || !view.selectedRuntimeName) return;
  view.busyAction = `bg-log-${jobId}`;
  render();
  try {
    const res = await app.callServerTool({
      name: "colab_bg_status",
      arguments: { job_id: jobId, tail: 80, session_name: view.selectedRuntimeName },
    });
    const data = res.structuredContent as { found?: boolean; job?: BgJobItem; error?: string } | undefined;
    if (res.isError || !data?.job) {
      banner = { kind: "warning", text: data?.error || `未找到任务 ${jobId}。` };
    } else {
      view.bgSelectedJob = data.job;
    }
  } catch (err) {
    banner = { kind: "danger", text: `获取日志失败：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleBgStop(jobId: string): Promise<void> {
  if (view.busyAction || !view.selectedRuntimeName) return;
  view.busyAction = `bg-stop-${jobId}`;
  render();
  try {
    const res = await app.callServerTool({
      name: "colab_bg_stop",
      arguments: { job_id: jobId, session_name: view.selectedRuntimeName },
    });
    if (res.isError) {
      const data = res.structuredContent as { error?: string } | undefined;
      banner = { kind: "danger", text: data?.error || "终止任务失败。" };
    } else {
      banner = { kind: "success", text: `已终止后台任务 [${jobId}]。` };
    }
    view.busyAction = null;
    await handleBgRefresh();
  } catch (err) {
    banner = { kind: "danger", text: `终止任务出错：${String(err)}` };
    view.busyAction = null;
    render();
  }
}

async function handleSaveTunnel(): Promise<void> {
  if (view.busyAction) return;
  if (!view.tunnelHostInput.trim() || !view.tunnelTokenInput.trim()) {
    banner = { kind: "warning", text: "请同时填写固定域名和 Cloudflare Named Tunnel Token。" };
    render();
    return;
  }
  view.busyAction = "save-tunnel";
  render();
  try {
    const res = await app.callServerTool({
      name: "app_save_tunnel_config",
      arguments: { hostname: view.tunnelHostInput.trim(), tunnel_token: view.tunnelTokenInput.trim() },
    });
    const data = res.structuredContent as { tunnel?: { configured: boolean; hostname: string | null }; error?: string } | undefined;
    if (res.isError) {
      banner = { kind: "danger", text: data?.error || "保存隧道配置失败。" };
    } else {
      view.tunnelTokenInput = "";
      if (data?.tunnel) view.state.tunnel = data.tunnel;
      banner = { kind: "success", text: `已安全保存固定域名 https://${data?.tunnel?.hostname || ""}（Token 仅存本地 0600）。` };
    }
  } catch (err) {
    banner = { kind: "danger", text: `保存失败：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleClearTunnel(): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = "clear-tunnel";
  render();
  try {
    const res = await app.callServerTool({ name: "app_clear_tunnel_config", arguments: {} });
    const data = res.structuredContent as { tunnel?: { configured: boolean; hostname: string | null } } | undefined;
    if (data?.tunnel) view.state.tunnel = data.tunnel;
    view.tunnelHostInput = "";
    view.tunnelTokenInput = "";
    banner = { kind: "info", text: "已清除本地保存的 Cloudflare Tunnel 配置。" };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleServeLlm(): Promise<void> {
  if (view.busyAction || !view.selectedRuntimeName) return;
  if (!view.serveModelInput.trim()) {
    banner = { kind: "warning", text: "请填写模型路径（如 /content/GLM-4.7-Flash）或 HuggingFace 模型 ID。" };
    render();
    return;
  }
  view.busyAction = "serve-llm";
  banner = { kind: "info", text: "正在部署 vLLM + Claude Code 双协议代理（后台异步启动）…" };
  render();
  try {
    const args: Record<string, unknown> = {
      model_id: view.serveModelInput.trim(),
      served_model_name: view.serveAliasInput.trim() || "claude-opus-4-6",
      dtype: view.serveDtypeInput || "auto",
      use_saved_tunnel: view.serveUseTunnel,
      session_name: view.selectedRuntimeName,
    };
    const parsedMax = Number(view.serveMaxLenInput);
    if (Number.isFinite(parsedMax) && parsedMax > 0) args.max_model_len = Math.floor(parsedMax);

    const res = await app.callServerTool({ name: "colab_serve_llm", arguments: args });
    const data = res.structuredContent as (ServeResult & { error?: string }) | undefined;
    if (res.isError || !data?.jobs) {
      banner = { kind: "danger", text: data?.error || "部署 LLM 网关失败。" };
      return;
    }
    view.serveResult = data;
    banner = {
      kind: "success",
      text: `推理网关已作为后台任务启动（${data.endpoint_url}），可点击「查看 vLLM 启动日志」跟踪加载进度。`,
    };
  } catch (err) {
    banner = { kind: "danger", text: `部署网关出错：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleSaveGuardrails(disableAll = false): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = "save-guardrails";
  render();
  try {
    const minBal = disableAll ? 0 : Number(view.guardMinBalInput || 0);
    const maxSpend = disableAll ? 0 : Number(view.guardMaxSpendInput || 0);
    const idleMin = disableAll ? 0 : Math.max(0, Math.floor(Number(view.guardIdleMinInput || 0)));
    const interval = Math.max(15, Math.floor(Number(view.guardIntervalInput || 60)));

    const res = await app.callServerTool({
      name: "app_update_guardrails",
      arguments: {
        min_balance_cu: minBal > 0 ? minBal : 0,
        max_spend_cu: maxSpend > 0 ? maxSpend : 0,
        idle_timeout_minutes: idleMin,
        auto_idle_by_tier: disableAll ? false : view.guardAutoTier,
        check_interval_seconds: interval,
      },
    });
    const data = res.structuredContent as (Partial<DashboardState> & { error?: string }) | undefined;
    if (res.isError) {
      banner = { kind: "danger", text: data?.error || "更新保护规则失败。" };
    } else if (data) {
      applySnapshot(data);
      syncGuardFormFromState(true);
      banner = {
        kind: "success",
        text: disableAll ? "已关闭全部自动释放规则。" : "算力保护与自动释放规则已生效并持久化。",
      };
    }
  } catch (err) {
    banner = { kind: "danger", text: `保存规则失败：${String(err)}` };
  } finally {
    view.busyAction = null;
    render();
  }
}

async function handleExtendIdle(): Promise<void> {
  if (view.busyAction) return;
  view.busyAction = "extend-idle";
  render();
  try {
    const res = await app.callServerTool({ name: "app_extend_idle", arguments: { extra_minutes: 30 } });
    const data = res.structuredContent as Partial<DashboardState> | undefined;
    if (!res.isError && data) {
      applySnapshot(data);
      banner = { kind: "success", text: "已为活跃实例续期 +30 分钟。" };
    }
  } finally {
    view.busyAction = null;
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
            `Use colab_execute(session_name="${rt.name}", code=...) or colab_bg_start for long jobs.`,
        },
      ],
    });
    banner = { kind: "success", text: `已将实例 [${rt.name}] 附加到下一条对话上下文。` };
  } catch (err) {
    banner = { kind: "danger", text: `附加上下文失败：${String(err)}` };
  }
  render();
}

async function copyElementText(root: HTMLElement, selector: string): Promise<void> {
  const target = root.querySelector<HTMLElement>(selector);
  if (!target) return;
  const text = target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement ? target.value : target.textContent || "";
  try {
    await navigator.clipboard.writeText(text);
    banner = { kind: "success", text: "已复制到剪贴板。" };
  } catch {
    if (target instanceof HTMLInputElement) target.select();
    document.execCommand("copy");
    banner = { kind: "info", text: "已选中内容，按 Cmd+C 复制。" };
  }
  render();
}

function render(): void {
  const root = document.getElementById("root");
  if (!root) return;

  view.canAttachContext = Boolean(app.getHostCapabilities()?.updateModelContext);
  const authed = view.state.auth.authenticated;

  const bannerHtml = banner
    ? `
      <div class="banner banner-${banner.kind}">
        <span>${esc(banner.text)}</span>
        <div class="row-gap">
          ${
            banner.actionWebAdopt
              ? `<button class="btn btn-primary btn-xs" data-action="start-web-adopt">🌐 去 Colab 网页选卡并自动接管</button>`
              : ""
          }
          <button class="banner-close" data-action="dismiss-banner">×</button>
        </div>
      </div>
    `
    : "";

  const tabsHtml = authed
    ? `
      <nav class="tabs">
        <button class="tab-btn ${view.activeTab === "runtimes" ? "tab-btn-active" : ""}" data-action="tab" data-tab="runtimes">⚡ 实例与终端</button>
        <button class="tab-btn ${view.activeTab === "jobs" ? "tab-btn-active" : ""}" data-action="tab" data-tab="jobs">🔧 后台任务</button>
        <button class="tab-btn ${view.activeTab === "serving" ? "tab-btn-active" : ""}" data-action="tab" data-tab="serving">🚀 LLM 网关</button>
        <button class="tab-btn ${view.activeTab === "guardrails" ? "tab-btn-active" : ""}" data-action="tab" data-tab="guardrails">🛡️ 保护与账单</button>
      </nav>
    `
    : "";

  let mainContent = `<div class="card muted">正在连接 Colab GPU 服务…</div>`;
  if (hasInitializedData) {
    if (!authed) {
      mainContent = renderAuthView(view);
    } else if (view.activeTab === "runtimes") {
      mainContent = renderRuntimesTab(view);
    } else if (view.activeTab === "jobs") {
      mainContent = renderJobsTab(view);
    } else if (view.activeTab === "serving") {
      mainContent = renderServingTab(view);
    } else {
      mainContent = renderGuardrailsTab(view);
    }
  }

  root.innerHTML = `
    <div class="shell">
      <header class="topbar">
        <div class="brand">
          <span class="brand-dot ${authed ? "dot-ok" : "dot-off"}"></span>
          <span class="brand-title">Colab GPU</span>
          <span class="badge badge-subtle">v${esc(view.state.server_version || "0.2.0")}</span>
          <span class="brand-account muted small">${authed ? esc(view.state.auth.email || "已登录") : "未登录"}</span>
        </div>
        <div class="topbar-actions">
          <button class="btn btn-ghost btn-sm" data-action="refresh" ${view.busyAction ? "disabled" : ""}>
            ${view.busyAction === "refresh" ? "刷新中…" : "↻ 刷新"}
          </button>
          ${authed ? `<button class="btn btn-ghost btn-sm" data-action="logout" ${view.busyAction ? "disabled" : ""}>退出</button>` : ""}
        </div>
      </header>
      ${authed ? renderBillingStrip(view) : ""}
      ${authed ? renderWebAdoptBar(view) : ""}
      ${bannerHtml}
      ${tabsHtml}
      <main class="content">${mainContent}</main>
    </div>
  `;

  bindEvents(root);
}

function bindEvents(root: HTMLElement): void {
  const bindVal = (sel: string, setter: (val: string) => void) => {
    const el = root.querySelector<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>(sel);
    if (el) el.addEventListener("input", () => setter(el.value));
  };
  const bindCheck = (sel: string, setter: (checked: boolean) => void) => {
    const el = root.querySelector<HTMLInputElement>(sel);
    if (el) el.addEventListener("change", () => setter(el.checked));
  };

  bindVal("#remote-code-input", (v) => (view.remoteCodeInput = v));
  bindVal("#session-name-input", (v) => (view.sessionNameInput = v));
  bindVal("#fallback-chain-input", (v) => (view.fallbackChainInput = v));
  bindCheck("#high-mem-checkbox", (c) => (view.selectedHighMem = c));
  bindVal("#code-editor", (v) => (view.codeInput = v));
  bindVal("#bg-name-input", (v) => (view.bgNameInput = v));
  bindVal("#bg-cmd-input", (v) => (view.bgCmdInput = v));
  bindVal("#tunnel-host-input", (v) => (view.tunnelHostInput = v));
  bindVal("#tunnel-token-input", (v) => (view.tunnelTokenInput = v));
  bindVal("#serve-model-input", (v) => (view.serveModelInput = v));
  bindVal("#serve-alias-input", (v) => (view.serveAliasInput = v));
  bindVal("#serve-maxlen-input", (v) => (view.serveMaxLenInput = v));
  bindVal("#serve-dtype-select", (v) => (view.serveDtypeInput = v));
  bindCheck("#serve-use-tunnel", (c) => (view.serveUseTunnel = c));
  bindVal("#guard-min-bal", (v) => (view.guardMinBalInput = v));
  bindVal("#guard-max-spend", (v) => (view.guardMaxSpendInput = v));
  bindVal("#guard-idle-min", (v) => (view.guardIdleMinInput = v));
  bindVal("#guard-interval", (v) => (view.guardIntervalInput = v));
  bindCheck("#guard-auto-tier", (c) => (view.guardAutoTier = c));

  root.querySelectorAll<HTMLElement>("[data-action]").forEach((el) => {
    el.addEventListener("click", async () => {
      const action = el.dataset.action;
      if (action === "dismiss-banner") {
        banner = null;
        render();
      } else if (action === "tab") {
        const t = el.dataset.tab as TabId | undefined;
        if (t) {
          view.activeTab = t;
          render();
          if (t === "jobs" && view.selectedRuntimeName && view.bgJobs.length === 0) {
            void handleBgRefresh();
          }
        }
      } else if (action === "refresh") {
        await handleRefresh();
      } else if (action === "logout") {
        await handleLogout();
      } else if (action === "login-loopback") {
        await handleStartLogin("loopback");
      } else if (action === "login-remote") {
        await handleStartLogin("remote");
      } else if (action === "reopen-url") {
        if (el.dataset.url) await openExternalUrl(el.dataset.url);
      } else if (action === "copy-text") {
        if (el.dataset.target) await copyElementText(root, el.dataset.target);
      } else if (action === "submit-remote-code") {
        await handleSubmitRemoteCode();
      } else if (action === "select-hw") {
        const hw = el.dataset.hw;
        if (hw) {
          view.selectedAccelerator = hw;
          const info = view.state.hardware_catalog.find((h) => h.id === hw);
          if (info && !info.supports_high_mem) view.selectedHighMem = false;
          render();
        }
      } else if (action === "set-fallback") {
        view.fallbackChainInput = el.dataset.chain || "";
        render();
      } else if (action === "start-web-adopt") {
        await handleStartWebAdopt();
      } else if (action === "cancel-web-adopt") {
        stopWebAdopt();
        render();
      } else if (action === "start-gpu") {
        await handleStartGpu();
      } else if (action === "select-rt") {
        if (el.dataset.rt) {
          view.selectedRuntimeName = el.dataset.rt;
          render();
        }
      } else if (action === "probe-telemetry") {
        if (el.dataset.rt) await handleProbeTelemetry(el.dataset.rt);
      } else if (action === "attach-rt") {
        const rt = view.state.runtimes.find((r) => r.name === el.dataset.rt);
        if (rt) await handleAttachRuntimeContext(rt);
      } else if (action === "restart-rt") {
        if (el.dataset.rt) await handleRestartKernel(el.dataset.rt);
      } else if (action === "stop-rt") {
        await handleStopGpu({ endpoint: el.dataset.ep, session_name: el.dataset.rt });
      } else if (action === "stop-all") {
        await handleStopGpu({ stop_all: true });
      } else if (action === "extend-idle") {
        await handleExtendIdle();
      } else if (action === "preset") {
        const key = el.dataset.preset;
        if (key && CODE_PRESETS[key]) {
          view.codeInput = CODE_PRESETS[key];
          render();
        }
      } else if (action === "run-code") {
        await handleExecuteCode();
      } else if (action === "bg-refresh") {
        await handleBgRefresh();
      } else if (action === "bg-start") {
        await handleBgStart();
      } else if (action === "bg-logs") {
        if (el.dataset.job) await handleBgLogs(el.dataset.job);
      } else if (action === "bg-stop") {
        if (el.dataset.job) await handleBgStop(el.dataset.job);
      } else if (action === "open-job-log") {
        const jid = el.dataset.job;
        if (jid) {
          view.activeTab = "jobs";
          render();
          await handleBgLogs(jid);
        }
      } else if (action === "save-tunnel") {
        await handleSaveTunnel();
      } else if (action === "clear-tunnel") {
        await handleClearTunnel();
      } else if (action === "serve-llm") {
        await handleServeLlm();
      } else if (action === "preset-floor") {
        view.guardMinBalInput = el.dataset.val ?? "";
        render();
      } else if (action === "preset-idle") {
        view.guardIdleMinInput = el.dataset.val ?? "0";
        render();
      } else if (action === "save-guardrails") {
        await handleSaveGuardrails(false);
      } else if (action === "disable-guardrails") {
        await handleSaveGuardrails(true);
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

  window.setTimeout(() => {
    if (!hasInitializedData && !view.busyAction) {
      void handleRefresh();
    }
  }, 450);
}

void boot();
