export interface HardwareItem {
  id: string;
  label: string;
  vram: string;
  kind: string;
  est_cu_per_hr: string;
  est_cu_num?: number;
  default_idle_minutes?: number;
  supports_high_mem: boolean;
  tier: string;
}

export interface RuntimeItem {
  name: string;
  managed: boolean;
  endpoint: string;
  accelerator: string;
  variant: string;
  shape: string;
  status: string;
  kernel_id?: string | null;
  last_execution?: string[] | null;
  idle_seconds_left?: number | null;
  idle_limit_minutes?: number | null;
}

export interface PendingLogin {
  method: "loopback" | "remote";
  status: "pending" | "completed" | "error" | "expired";
  auth_url?: string | null;
  error?: string | null;
  instructions?: string;
}

export interface GuardrailConfig {
  min_balance_cu: number | null;
  idle_timeout_minutes: number;
  auto_idle_by_tier: boolean;
  max_spend_cu: number | null;
  spend_baseline_cu: number | null;
  check_interval_seconds: number;
}

export interface BillingEntry {
  timestamp: string;
  name: string;
  endpoint: string;
  accelerator: string;
  duration_minutes: number | null;
  start_balance_cu: number | null;
  end_balance_cu: number | null;
  spent_cu: number | null;
  reason: string;
}

export interface GuardrailSnapshot {
  config: GuardrailConfig;
  watchdog_running: boolean;
  last_check_at: string | null;
  remaining_until_floor_cu: number | null;
  spent_since_baseline_cu: number | null;
  idle_seconds_left_by_endpoint: Record<string, number>;
  idle_limit_minutes_by_endpoint?: Record<string, number>;
  last_trigger?: {
    timestamp: string;
    rule: string;
    reason: string;
    stopped_count: number;
  } | null;
  recent_bills: BillingEntry[];
}

export interface TunnelSummary {
  configured: boolean;
  hostname: string | null;
}

export interface DashboardState {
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
  guardrails?: GuardrailSnapshot | null;
  tunnel?: TunnelSummary | null;
  colab_web_url?: string;
  server_version?: string;
}

export interface ExecOutput {
  session_name: string;
  accelerator: string;
  elapsed_ms: number;
  ok: boolean;
  reconnected?: boolean;
  redacted?: boolean;
  stdout: string;
  stderr: string;
  result: string;
  errors: Array<{ ename: string; evalue: string; traceback?: string[] }>;
  saved_images: string[];
}

export interface TelemetryData {
  session_name: string;
  accelerator: string;
  gpu?: {
    name: string;
    vram_used_mib: number;
    vram_total_mib: number;
    vram_used_gb: number;
    vram_total_gb: number;
    vram_percent: number;
    utilization_percent: number | null;
    temperature_c: number | null;
  } | null;
  services: Array<{ name: string; port: number | null; status: string }>;
  proxy_stats?: {
    requests: number;
    last_request_ts: number;
    started_ts: number;
    canonical_model?: string;
    real_model?: string;
  } | null;
  bg_jobs_running: number;
  bg_jobs_total: number;
}

export interface BgJobItem {
  job_id: string;
  name: string;
  pid: number;
  status: string;
  alive: boolean;
  exit_code: number | null;
  uptime_seconds: number;
  log_path: string;
  log_bytes: number;
  command_preview: string;
  log_tail?: string;
}

export interface ServeResult {
  session_name: string;
  accelerator: string;
  model_id: string;
  served_model_name: string;
  dtype: string;
  max_model_len: number;
  endpoint_url: string;
  tunnel_mode: string;
  api_key: string;
  jobs: {
    vllm: { job_id: string; pid: number };
    proxy: { job_id: string; pid: number };
    tunnel?: { job_id: string; pid: number } | null;
  };
  snippets: {
    claude_code_cmd: string;
    openai_curl: string;
  };
}
