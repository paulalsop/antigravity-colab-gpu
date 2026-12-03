import type {
  BgJobItem,
  DashboardState,
  ExecOutput,
  RuntimeItem,
  ServeResult,
  TelemetryData,
} from "./types";

export type TabId = "runtimes" | "jobs" | "serving" | "guardrails";

export interface UiViewState {
  state: DashboardState;
  activeTab: TabId;
  selectedAccelerator: string;
  selectedHighMem: boolean;
  fallbackChainInput: string;
  sessionNameInput: string;
  selectedRuntimeName: string;
  codeInput: string;
  execOutput: ExecOutput | null;
  showRemoteFallback: boolean;
  remoteCodeInput: string;
  busyAction: string | null;
  canAttachContext: boolean;
  webAdoptActive: boolean;
  webAdoptSeconds: number;
  telemetryByRuntime: Record<string, TelemetryData>;
  bgJobs: BgJobItem[];
  bgSelectedJob: BgJobItem | null;
  bgCmdInput: string;
  bgNameInput: string;
  tunnelHostInput: string;
  tunnelTokenInput: string;
  serveModelInput: string;
  serveAliasInput: string;
  serveMaxLenInput: string;
  serveDtypeInput: string;
  serveUseTunnel: boolean;
  serveResult: ServeResult | null;
  guardMinBalInput: string;
  guardMaxSpendInput: string;
  guardIdleMinInput: string;
  guardAutoTier: boolean;
  guardIntervalInput: string;
}

export function esc(str: string | null | undefined): string {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtMinutes(sec: number | null | undefined): string {
  if (sec == null) return "";
  const m = Math.max(0, Math.ceil(sec / 60));
  return `${m} 分钟`;
}

export function renderAuthView(v: UiViewState): string {
  const pending = v.state.auth.pending_login;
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
            点击下方按钮将在系统浏览器打开 Google 官方 OAuth 授权页；授权完成后本地自动保存 Refresh Token（0600 私有权限），后续可直接在对话或面板调用 T4 / L4 / A100 / G4 (96GB) / H100 / TPU。
          </p>
        </div>
      </div>

      <div class="auth-actions">
        <button class="btn btn-primary btn-lg" data-action="login-loopback" ${v.busyAction ? "disabled" : ""}>
          ${v.busyAction === "login-loopback" ? "正在生成登录链接…" : "🌐 打开 Google 网页一键登录"}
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
            <button class="btn btn-ghost" data-action="copy-text" data-target="#auth-url-copy">复制</button>
          </div>
        </div>
      `
          : ""
      }

      <div class="divider"></div>

      <details ${v.showRemoteFallback ? "open" : ""}>
        <summary class="muted small" style="cursor:pointer;">备用方案：本地回调受限时使用远程授权码模式</summary>
        <div class="remote-box">
          <div class="row-gap">
            <button class="btn btn-secondary" data-action="login-remote" ${v.busyAction ? "disabled" : ""}>
              ${v.busyAction === "login-remote" ? "正在生成…" : "1. 打开远程授权页获取授权码"}
            </button>
            ${
              isRemotePending
                ? `<button class="btn btn-ghost" data-action="copy-text" data-target="#auth-url-copy">复制链接</button>`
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
              value="${esc(v.remoteCodeInput)}"
            />
            <button class="btn btn-primary" data-action="submit-remote-code" ${v.busyAction ? "disabled" : ""}>
              ${v.busyAction === "submit-code" ? "校验中…" : "确认登录"}
            </button>
          </div>
        </div>
      </details>
    </section>
  `;
}

export function renderBillingStrip(v: UiViewState): string {
  const { runtimes, usage, guardrails } = v.state;
  const burnActive = runtimes.length > 0 || (usage?.rate_cu_per_hr ?? 0) > 0;
  if (!burnActive) return "";

  const cfg = guardrails?.config;
  const hwSummary = runtimes.map((r) => r.accelerator).join(" + ") || "GPU";
  const rateText = usage ? `${usage.rate_cu_per_hr.toFixed(2)} CU/hr` : "计费中";

  const guardParts: string[] = [];
  if (cfg?.min_balance_cu != null) {
    const margin = guardrails?.remaining_until_floor_cu;
    const mStr = margin != null ? `（余量 ${margin.toFixed(1)} CU）` : "";
    guardParts.push(`🛡️ 保底 ≤ ${cfg.min_balance_cu} CU${mStr}`);
  }
  if (cfg?.max_spend_cu != null) {
    const spent = guardrails?.spent_since_baseline_cu ?? 0;
    guardParts.push(`💰 预算 ${spent.toFixed(1)}/${cfg.max_spend_cu} CU`);
  }

  const minIdleSec = runtimes
    .map((r) => r.idle_seconds_left)
    .filter((x): x is number => typeof x === "number")
    .sort((a, b) => a - b)[0];
  const hasIdleTimer = minIdleSec !== undefined;
  if (hasIdleTimer) {
    guardParts.push(`⏱ 距闲置释放还有 ${fmtMinutes(minIdleSec)}`);
  }

  return `
    <div class="burn-strip">
      <div class="burn-strip-left">
        <strong>🔥 ${esc(hwSummary)} 计费中 · ${esc(rateText)}</strong>
        ${guardParts.map((p) => `<span class="badge badge-warn">${esc(p)}</span>`).join("")}
      </div>
      <div class="burn-strip-actions">
        ${
          hasIdleTimer
            ? `<button class="btn btn-secondary btn-sm" data-action="extend-idle" ${v.busyAction ? "disabled" : ""}>+30分钟续期</button>`
            : ""
        }
        <button class="btn btn-danger btn-sm" data-action="stop-all" ${v.busyAction ? "disabled" : ""}>⏹ 立即停止释放</button>
      </div>
    </div>
  `;
}

export function renderWebAdoptBar(v: UiViewState): string {
  if (!v.webAdoptActive) return "";
  return `
    <div class="web-adopt-box">
      <div class="row-gap">
        <span class="pulse-dot"></span>
        <span><strong>网页开卡自动接管监听中…</strong>（已等待 ${v.webAdoptSeconds}s）在 Colab 网页点「连接 GPU」成功后，本面板将在 3 秒内自动接管。</span>
      </div>
      <div class="row-gap">
        <button class="btn btn-secondary btn-sm" data-action="reopen-url" data-url="${esc(v.state.colab_web_url || "https://colab.research.google.com")}">打开 Colab 网页</button>
        <button class="btn btn-ghost btn-sm" data-action="cancel-web-adopt">取消监听</button>
      </div>
    </div>
  `;
}

function renderRuntimeTelemetry(tele: TelemetryData | undefined): string {
  if (!tele) return "";
  const gpu = tele.gpu;
  const svcs = tele.services || [];
  const pstats = tele.proxy_stats;

  const gpuLine = gpu
    ? `
      <div class="row-gap" style="justify-content:space-between;">
        <span><strong>${esc(gpu.name)}</strong> · 显存 ${gpu.vram_used_gb.toFixed(1)} / ${gpu.vram_total_gb.toFixed(1)} GB (${gpu.vram_percent}%)</span>
        <span class="muted small">
          ${gpu.utilization_percent != null ? `利用率 ${gpu.utilization_percent}%` : ""}
          ${gpu.temperature_c != null ? ` · ${gpu.temperature_c}°C` : ""}
        </span>
      </div>
      <div class="vram-bar-wrap"><div class="vram-bar-fill" style="width:${Math.min(100, Math.max(2, gpu.vram_percent))}%"></div></div>
    `
    : `<div class="muted small">无 NVIDIA GPU（CPU / TPU 运行时）</div>`;

  const svcChips = svcs
    .map((s) => `<span class="badge badge-info">${esc(s.name)}${s.port ? ` :${s.port}` : ""}</span>`)
    .join("");
  const proxyNote = pstats
    ? `<span class="badge badge-ok">代理请求 ${pstats.requests} 次 (${esc(pstats.canonical_model || "LLM")})</span>`
    : "";
  const jobNote =
    tele.bg_jobs_running > 0
      ? `<span class="badge badge-subtle">后台任务 ${tele.bg_jobs_running} 运行中</span>`
      : "";

  return `
    <div class="tele-box">
      ${gpuLine}
      <div class="row-gap">
        ${svcChips || `<span class="muted tiny">未检测到 vLLM / 隧道服务</span>`}
        ${proxyNote}
        ${jobNote}
      </div>
    </div>
  `;
}

export function renderRuntimesTab(v: UiViewState): string {
  const { usage, runtimes, hardware_catalog, guardrails } = v.state;
  const burnActive = (usage?.rate_cu_per_hr ?? 0) > 0;
  const currentHw = hardware_catalog.find((h) => h.id === v.selectedAccelerator);

  // Pre-launch runtime estimate
  let estMsg = "选择型号查看预计可运行时间";
  if (currentHw && usage && currentHw.est_cu_num && currentHw.est_cu_num > 0) {
    const totalHrs = usage.balance_cu / currentHw.est_cu_num;
    estMsg = `预估：${currentHw.id} (${currentHw.est_cu_per_hr} CU/h) 以当前余额最多约可运行 ${totalHrs.toFixed(1)} 小时`;
    const floor = guardrails?.config?.min_balance_cu;
    if (floor != null && usage.balance_cu > floor) {
      const safeHrs = (usage.balance_cu - floor) / currentHw.est_cu_num;
      estMsg += `（距 ${floor} CU 保底线约 ${safeHrs.toFixed(1)} 小时）`;
    }
  }

  const floorSub =
    guardrails?.config?.min_balance_cu != null
      ? `保底 ≤ ${guardrails.config.min_balance_cu} CU · 看门狗${guardrails.watchdog_running ? "守护中" : "未启动"}`
      : v.state.usage_error || "Colab Compute Units";

  const metricsHtml = `
    <section class="metrics-grid">
      <div class="metric-card">
        <div class="metric-label">剩余算力单元 (CU)</div>
        <div class="metric-value">${usage ? usage.balance_cu.toFixed(2) : "—"}</div>
        <div class="metric-sub">${esc(floorSub)}</div>
      </div>
      <div class="metric-card ${burnActive ? "metric-warn" : ""}">
        <div class="metric-label">当前消耗速率</div>
        <div class="metric-value">${usage ? `${usage.rate_cu_per_hr.toFixed(2)} /hr` : "—"}</div>
        <div class="metric-sub">${burnActive && usage ? `按当前速率约可撑 ${(usage.balance_cu / Math.max(0.01, usage.rate_cu_per_hr)).toFixed(1)} 小时` : "当前无消耗"}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">活跃实例</div>
        <div class="metric-value">${runtimes.length}</div>
        <div class="metric-sub">${usage ? `服务端登记 ${usage.assignments_count} 个` : "Active Runtimes"}</div>
      </div>
    </section>
  `;

  const hwButtons = hardware_catalog
    .map((hw) => {
      const active = hw.id === v.selectedAccelerator;
      return `
        <button class="hw-chip ${active ? "hw-chip-active" : ""}" data-action="select-hw" data-hw="${esc(hw.id)}" type="button">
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
        <div class="preset-group">
          <button class="btn btn-ghost btn-xs" data-action="set-fallback" data-chain="G4,A100,H100,L4">顺延: 高端卡</button>
          <button class="btn btn-ghost btn-xs" data-action="set-fallback" data-chain="L4,T4">顺延: 性价比</button>
          <button class="btn btn-secondary btn-xs" data-action="start-web-adopt">🌐 网页开卡接管</button>
        </div>
      </div>
      <div class="hw-grid">${hwButtons}</div>
      <div class="est-bar">
        <span>${esc(estMsg)}</span>
        <span class="muted tiny">503 回退链支持逗号分隔</span>
      </div>
      <div class="launch-bar">
        <input class="input" id="session-name-input" type="text" placeholder="实例名称（可选）" value="${esc(v.sessionNameInput)}" />
        <input class="input mono" id="fallback-chain-input" type="text" placeholder="503 备选顺延，如 A100,L4,T4" value="${esc(v.fallbackChainInput)}" />
        <label class="checkbox-label ${currentHw && !currentHw.supports_high_mem ? "disabled-text" : ""}">
          <input type="checkbox" id="high-mem-checkbox" ${v.selectedHighMem && currentHw?.supports_high_mem ? "checked" : ""} ${currentHw && !currentHw.supports_high_mem ? "disabled" : ""} />
          <span>高内存</span>
        </label>
        <button class="btn btn-primary" data-action="start-gpu" ${v.busyAction ? "disabled" : ""}>
          ${v.busyAction === "start-gpu" ? "分配中…" : `启动 ${esc(v.selectedAccelerator)}`}
        </button>
      </div>
    </section>
  `;

  const runtimesList =
    runtimes.length === 0
      ? `<div class="empty-state muted">当前没有运行中的 Colab 实例。选择上方型号点击「启动」，或点击「🌐 网页开卡接管」。</div>`
      : runtimes
          .map((rt: RuntimeItem) => {
            const isSel = rt.name === v.selectedRuntimeName;
            const tele = v.telemetryByRuntime[rt.name];
            return `
              <div class="rt-card ${isSel ? "rt-card-selected" : ""}">
                <div class="rt-row">
                  <div class="rt-info">
                    <div class="rt-title">
                      <span class="badge badge-hw">${esc(rt.accelerator)}</span>
                      <strong>${esc(rt.name)}</strong>
                      <span class="badge badge-subtle">${esc(rt.shape)}</span>
                      <span class="badge ${rt.status.startsWith("BUSY") ? "badge-warn" : "badge-ok"}">${esc(rt.status)}</span>
                      ${rt.idle_seconds_left != null ? `<span class="badge badge-warn">⏱ ${esc(fmtMinutes(rt.idle_seconds_left))}</span>` : ""}
                      ${!rt.managed ? `<span class="badge badge-subtle">网页接管</span>` : ""}
                    </div>
                    <div class="muted tiny mono">${esc(rt.endpoint)}</div>
                  </div>
                  <div class="rt-actions">
                    ${
                      !isSel
                        ? `<button class="btn btn-ghost btn-sm" data-action="select-rt" data-rt="${esc(rt.name)}">选中</button>`
                        : `<span class="selected-tag">当前目标</span>`
                    }
                    <button class="btn btn-ghost btn-sm" data-action="probe-telemetry" data-rt="${esc(rt.name)}" ${v.busyAction ? "disabled" : ""}>
                      ${v.busyAction === `tele-${rt.name}` ? "探测中…" : "📊 硬件遥测"}
                    </button>
                    ${
                      v.canAttachContext
                        ? `<button class="btn btn-ghost btn-sm" data-action="attach-rt" data-rt="${esc(rt.name)}">发给对话</button>`
                        : ""
                    }
                    <button class="btn btn-secondary btn-sm" data-action="restart-rt" data-rt="${esc(rt.name)}" title="重启内核清空显存，保留文件与实例" ${v.busyAction ? "disabled" : ""}>🧹 清空显存</button>
                    <button class="btn btn-danger btn-sm" data-action="stop-rt" data-ep="${esc(rt.endpoint)}" data-rt="${esc(rt.name)}" title="释放整机并停止计费" ${v.busyAction ? "disabled" : ""}>⏹ 停止释放</button>
                  </div>
                </div>
                ${renderRuntimeTelemetry(tele)}
              </div>
            `;
          })
          .join("");

  const runtimesHtml = `
    <section class="card">
      <div class="section-head">
        <h3>活跃实例 (${runtimes.length})</h3>
        <span class="muted tiny">「清空显存」仅重启内核保留 GPU；「停止释放」销毁实例停计费</span>
      </div>
      <div class="rt-list">${runtimesList}</div>
    </section>
  `;

  const outputHtml = v.execOutput
    ? `
      <div class="exec-result">
        <div class="exec-meta">
          <span>目标：<strong>${esc(v.execOutput.session_name)}</strong> (${esc(v.execOutput.accelerator)})</span>
          <span>耗时：${v.execOutput.elapsed_ms} ms</span>
          <span class="badge ${v.execOutput.ok ? "badge-ok" : "badge-danger"}">${v.execOutput.ok ? "OK" : "ERROR"}</span>
          ${v.execOutput.reconnected ? `<span class="badge badge-info">已自动重连</span>` : ""}
          ${v.execOutput.redacted ? `<span class="badge badge-subtle">已脱敏</span>` : ""}
        </div>
        ${v.execOutput.stdout ? `<pre class="code-out">${esc(v.execOutput.stdout)}</pre>` : ""}
        ${v.execOutput.result ? `<pre class="code-out">${esc(v.execOutput.result)}</pre>` : ""}
        ${v.execOutput.stderr ? `<pre class="code-out code-out-err">${esc(v.execOutput.stderr)}</pre>` : ""}
        ${
          v.execOutput.errors?.length
            ? `<pre class="code-out code-out-err">${esc(
                v.execOutput.errors
                  .map((e) => (e.traceback?.length ? e.traceback.join("") : `${e.ename}: ${e.evalue}`))
                  .join("\n")
              )}</pre>`
            : ""
        }
        ${v.execOutput.saved_images?.length ? `<div class="muted tiny">已保存图像：${esc(v.execOutput.saved_images.join(", "))}</div>` : ""}
      </div>
    `
    : "";

  const consoleHtml = `
    <section class="card">
      <div class="section-head">
        <h3>快速 GPU 终端 ${v.selectedRuntimeName ? `<span class="badge badge-subtle">${esc(v.selectedRuntimeName)}</span>` : ""}</h3>
        <div class="preset-group">
          <button class="btn btn-ghost btn-sm" data-action="preset" data-preset="nvidia">nvidia-smi</button>
          <button class="btn btn-ghost btn-sm" data-action="preset" data-preset="pytorch">PyTorch CUDA</button>
          <button class="btn btn-ghost btn-sm" data-action="preset" data-preset="sysinfo">内存/磁盘</button>
        </div>
      </div>
      <textarea class="code-editor mono" id="code-editor" rows="4" placeholder="输入 Python 代码或 !shell 命令…">${esc(v.codeInput)}</textarea>
      <div class="console-footer">
        <span class="muted tiny">默认自动重连自愈 + 敏感凭证脱敏；超长任务请用「后台任务」页签</span>
        <button class="btn btn-primary" data-action="run-code" ${v.busyAction || !v.selectedRuntimeName ? "disabled" : ""}>
          ${v.busyAction === "exec" ? "运行中…" : "▶ 运行"}
        </button>
      </div>
      ${outputHtml}
    </section>
  `;

  return metricsHtml + launchHtml + runtimesHtml + consoleHtml;
}

export function renderJobsTab(v: UiViewState): string {
  const noRt = !v.selectedRuntimeName;
  const rows =
    v.bgJobs.length === 0
      ? `<div class="empty-state muted">当前实例暂无后台任务记录。点击「刷新列表」或在下方启动长任务。</div>`
      : v.bgJobs
          .map((j) => {
            const badgeCls = j.alive ? "badge-ok" : j.exit_code === 0 ? "badge-subtle" : "badge-danger";
            const statusText = j.alive ? `RUNNING (${j.uptime_seconds}s)` : `${j.status.toUpperCase()}${j.exit_code != null ? ` (${j.exit_code})` : ""}`;
            return `
              <div class="rt-card">
                <div class="rt-row">
                  <div>
                    <div class="rt-title">
                      <strong>${esc(j.name)}</strong>
                      <span class="badge ${badgeCls}">${esc(statusText)}</span>
                      <span class="badge badge-subtle mono">PID ${j.pid}</span>
                    </div>
                    <div class="muted tiny mono">${esc(j.job_id)} · ${esc(j.command_preview)}</div>
                  </div>
                  <div class="rt-actions">
                    <button class="btn btn-secondary btn-sm" data-action="bg-logs" data-job="${esc(j.job_id)}" ${v.busyAction ? "disabled" : ""}>查看日志</button>
                    ${
                      j.alive
                        ? `<button class="btn btn-danger btn-sm" data-action="bg-stop" data-job="${esc(j.job_id)}" ${v.busyAction ? "disabled" : ""}>终止</button>`
                        : ""
                    }
                  </div>
                </div>
              </div>
            `;
          })
          .join("");

  const logBox = v.bgSelectedJob
    ? `
      <section class="card">
        <div class="section-head">
          <h3>日志输出：${esc(v.bgSelectedJob.name)} <span class="badge badge-subtle mono">${esc(v.bgSelectedJob.job_id)}</span></h3>
          <button class="btn btn-ghost btn-sm" data-action="bg-logs" data-job="${esc(v.bgSelectedJob.job_id)}" ${v.busyAction ? "disabled" : ""}>↻ 刷新日志</button>
        </div>
        <pre class="code-out">${esc(v.bgSelectedJob.log_tail || "(日志暂为空)")}</pre>
      </section>
    `
    : "";

  return `
    <section class="card">
      <div class="section-head">
        <h3>启动独立后台长任务（突破 3 分钟超时）</h3>
        <button class="btn btn-secondary btn-sm" data-action="bg-refresh" ${v.busyAction || noRt ? "disabled" : ""}>
          ${v.busyAction === "bg-refresh" ? "刷新中…" : "↻ 刷新列表"}
        </button>
      </div>
      <div class="launch-bar">
        <input class="input" id="bg-name-input" type="text" style="max-width:170px;" placeholder="任务名（如 dl-model）" value="${esc(v.bgNameInput)}" />
        <input class="input mono" id="bg-cmd-input" type="text" placeholder="Shell 命令，如 huggingface-cli download ..." value="${esc(v.bgCmdInput)}" />
        <button class="btn btn-primary" data-action="bg-start" ${v.busyAction || noRt ? "disabled" : ""}>
          ${v.busyAction === "bg-start" ? "启动中…" : "▶ 后台启动"}
        </button>
      </div>
      <div class="rt-list">${rows}</div>
    </section>
    ${logBox}
  `;
}

export function renderServingTab(v: UiViewState): string {
  const tunnel = v.state.tunnel;
  const noRt = !v.selectedRuntimeName;
  const res = v.serveResult;

  const tunnelCard = `
    <section class="card">
      <div class="section-head">
        <h3>Cloudflare Named Tunnel 持久化配置</h3>
        ${
          tunnel?.configured
            ? `<span class="badge badge-ok">已配置：https://${esc(tunnel.hostname)}</span>`
            : `<span class="badge badge-subtle">未配置（仅本机 8001）</span>`
        }
      </div>
      <p class="muted small" style="margin:0;">
        Token 仅保存在本地插件私有目录（权限 0600），<strong>绝不经过大模型上下文</strong>，新开任意 Colab 卡即可一键复用固定域名。
      </p>
      <div class="form-grid">
        <div class="field">
          <label>固定域名 (Hostname)</label>
          <input class="input mono" id="tunnel-host-input" type="text" placeholder="例如 llm.example.com" value="${esc(v.tunnelHostInput)}" />
        </div>
        <div class="field">
          <label>Cloudflare Named Tunnel Token</label>
          <input class="input mono" id="tunnel-token-input" type="password" placeholder="粘贴 eyJh...（保存后不回显）" value="${esc(v.tunnelTokenInput)}" />
        </div>
      </div>
      <div class="row-gap">
        <button class="btn btn-primary btn-sm" data-action="save-tunnel" ${v.busyAction ? "disabled" : ""}>🔒 安全保存隧道</button>
        ${
          tunnel?.configured
            ? `<button class="btn btn-danger btn-sm" data-action="clear-tunnel" ${v.busyAction ? "disabled" : ""}>清除已存配置</button>`
            : ""
        }
      </div>
    </section>
  `;

  const resultCard = res
    ? `
      <section class="card">
        <div class="section-head">
          <h3>网关已启动 · ${esc(res.endpoint_url)}</h3>
          <button class="btn btn-secondary btn-sm" data-action="open-job-log" data-job="${esc(res.jobs.vllm.job_id)}">查看 vLLM 启动日志</button>
        </div>
        <div class="muted small">
          模型：<code>${esc(res.model_id)}</code> → 对外别名 <code>${esc(res.served_model_name)}</code> · <code>max_model_len=${res.max_model_len}</code> · <code>dtype=${esc(res.dtype)}</code>
        </div>
        <div class="field">
          <div class="section-head">
            <label>Claude Code 一键启动命令</label>
            <button class="btn btn-ghost btn-xs" data-action="copy-text" data-target="#claude-cmd-out">复制命令</button>
          </div>
          <pre class="code-out" id="claude-cmd-out">${esc(res.snippets.claude_code_cmd)}</pre>
        </div>
        <div class="field">
          <div class="section-head">
            <label>OpenAI 兼容测试命令 (curl)</label>
            <button class="btn btn-ghost btn-xs" data-action="copy-text" data-target="#openai-cmd-out">复制</button>
          </div>
          <pre class="code-out" id="openai-cmd-out">${esc(res.snippets.openai_curl)}</pre>
        </div>
      </section>
    `
    : "";

  const launchCard = `
    <section class="card">
      <div class="section-head">
        <h3>一键 vLLM + Claude Code 双协议推理网关</h3>
        <span class="badge badge-subtle">${noRt ? "请先启动 GPU" : `目标：${esc(v.selectedRuntimeName)}`}</span>
      </div>
      <div class="form-grid">
        <div class="field">
          <label>模型本地路径或 HuggingFace ID</label>
          <input class="input mono" id="serve-model-input" type="text" placeholder="/content/GLM-4.7-Flash 或 Qwen/Qwen3-30B-A3B" value="${esc(v.serveModelInput)}" />
        </div>
        <div class="field">
          <label>对外单一模型名称 (Claude Code 兼容)</label>
          <input class="input mono" id="serve-alias-input" type="text" placeholder="claude-opus-4-6" value="${esc(v.serveAliasInput)}" />
        </div>
        <div class="field">
          <label>最大上下文 max_model_len（留空按显存自动）</label>
          <input class="input mono" id="serve-maxlen-input" type="number" placeholder="自动（如 A100-80G → 131072 / 202752）" value="${esc(v.serveMaxLenInput)}" />
        </div>
        <div class="field">
          <label>精度 (dtype)</label>
          <select class="select" id="serve-dtype-select">
            <option value="auto" ${v.serveDtypeInput === "auto" ? "selected" : ""}>auto（按显卡自动）</option>
            <option value="bfloat16" ${v.serveDtypeInput === "bfloat16" ? "selected" : ""}>bfloat16</option>
            <option value="float16" ${v.serveDtypeInput === "float16" ? "selected" : ""}>float16</option>
          </select>
        </div>
      </div>
      <div class="console-footer">
        <label class="checkbox-label">
          <input type="checkbox" id="serve-use-tunnel" ${v.serveUseTunnel ? "checked" : ""} />
          <span>同时启动已保存的 Cloudflare Named Tunnel${tunnel?.hostname ? ` (${esc(tunnel.hostname)})` : ""}</span>
        </label>
        <button class="btn btn-primary" data-action="serve-llm" ${v.busyAction || noRt ? "disabled" : ""}>
          ${v.busyAction === "serve-llm" ? "正在部署网关…" : "🚀 一键部署推理网关"}
        </button>
      </div>
    </section>
  `;

  return tunnelCard + launchCard + resultCard;
}

export function renderGuardrailsTab(v: UiViewState): string {
  const g = v.state.guardrails;
  const bills = g?.recent_bills || [];

  const triggerBanner = g?.last_trigger
    ? `<div class="banner banner-warning"><span>最近自动释放：[${esc(g.last_trigger.rule)}] ${esc(g.last_trigger.reason)}</span></div>`
    : "";

  const billRows =
    bills.length === 0
      ? `<div class="empty-state muted">尚无已释放会话的账单记录。每次停止释放 GPU 时会自动记账。</div>`
      : `
        <table class="bill-table">
          <thead>
            <tr>
              <th>时间 (UTC)</th>
              <th>实例 / 机型</th>
              <th>时长</th>
              <th>实际消耗</th>
              <th>释放原因</th>
            </tr>
          </thead>
          <tbody>
            ${bills
              .map(
                (b) => `
              <tr>
                <td class="mono tiny">${esc(b.timestamp.slice(0, 19).replace("T", " "))}</td>
                <td><strong>${esc(b.accelerator)}</strong> <span class="muted">${esc(b.name)}</span></td>
                <td>${b.duration_minutes != null ? `${b.duration_minutes}m` : "—"}</td>
                <td class="mono">${b.spent_cu != null ? `${b.spent_cu.toFixed(2)} CU` : "—"}</td>
                <td class="tiny">${esc(b.reason)}</td>
              </tr>
            `
              )
              .join("")}
          </tbody>
        </table>
      `;

  return `
    ${triggerBanner}
    <section class="card">
      <div class="section-head">
        <h3>自动释放看门狗设置</h3>
        <span class="badge ${g?.watchdog_running ? "badge-ok" : "badge-subtle"}">
          ${g?.watchdog_running ? "🟢 看门狗守护中" : "看门狗未运行"}
        </span>
      </div>

      <div class="form-grid">
        <div class="field">
          <label>保底算力水位 (CU) — 剩余 ≤ 此值自动停止全部 GPU</label>
          <input class="input mono" id="guard-min-bal" type="number" step="10" min="0" placeholder="留空或 0 表示关闭" value="${esc(v.guardMinBalInput)}" />
          <div class="preset-group">
            <button class="btn btn-ghost btn-xs" data-action="preset-floor" data-val="">关闭</button>
            <button class="btn btn-ghost btn-xs" data-action="preset-floor" data-val="100">100 CU</button>
            <button class="btn btn-ghost btn-xs" data-action="preset-floor" data-val="300">300 CU</button>
            <button class="btn btn-ghost btn-xs" data-action="preset-floor" data-val="500">500 CU</button>
          </div>
        </div>

        <div class="field">
          <label>单次会话预算上限 (CU) — 消费达此上限自动停机</label>
          <input class="input mono" id="guard-max-spend" type="number" step="5" min="0" placeholder="留空或 0 表示关闭" value="${esc(v.guardMaxSpendInput)}" />
        </div>

        <div class="field">
          <label>固定闲置释放超时（分钟，0 表示关闭）</label>
          <input class="input mono" id="guard-idle-min" type="number" step="5" min="0" placeholder="0" value="${esc(v.guardIdleMinInput)}" />
          <div class="preset-group">
            <button class="btn btn-ghost btn-xs" data-action="preset-idle" data-val="0">关闭</button>
            <button class="btn btn-ghost btn-xs" data-action="preset-idle" data-val="30">30 分钟</button>
            <button class="btn btn-ghost btn-xs" data-action="preset-idle" data-val="60">60 分钟</button>
          </div>
        </div>

        <div class="field">
          <label>巡检间隔（秒，最低 15s）</label>
          <input class="input mono" id="guard-interval" type="number" step="15" min="15" value="${esc(v.guardIntervalInput)}" />
        </div>
      </div>

      <label class="checkbox-label">
        <input type="checkbox" id="guard-auto-tier" ${v.guardAutoTier ? "checked" : ""} />
        <span>按机型启用默认闲置超时（T4/L4/CPU = 60m，A100/G4/H100 = 30m；若外部推理代理有请求会自动续期）</span>
      </label>

      <div class="console-footer">
        <span class="muted tiny">${g?.last_check_at ? `上次巡检：${esc(g.last_check_at.slice(0, 19).replace("T", " "))} UTC` : "开启任意规则后每分钟自动巡检"}</span>
        <div class="row-gap">
          <button class="btn btn-ghost btn-sm" data-action="disable-guardrails" ${v.busyAction ? "disabled" : ""}>全部关闭</button>
          <button class="btn btn-primary" data-action="save-guardrails" ${v.busyAction ? "disabled" : ""}>
            ${v.busyAction === "save-guardrails" ? "保存中…" : "💾 保存保护规则"}
          </button>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="section-head">
        <h3>历史会话账单 (最近 ${bills.length} 次)</h3>
      </div>
      ${billRows}
    </section>
  `;
}
