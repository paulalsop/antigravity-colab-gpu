"""Remote execution helpers for detached background jobs, GPU telemetry, and process cleanup."""

from __future__ import annotations

import json
from typing import Any, Optional

JOB_ROOT = "/tmp/colab_mcp_jobs"
JSON_START_MARKER = "__COLAB_MCP_JSON_BEGIN__"
JSON_END_MARKER = "__COLAB_MCP_JSON_END__"


def parse_marked_json(stdout: str) -> dict[str, Any]:
    """Extract the last JSON object wrapped in our stdout markers."""
    start = stdout.rfind(JSON_START_MARKER)
    end = stdout.rfind(JSON_END_MARKER)
    if start == -1 or end == -1 or end <= start:
        raise RuntimeError(f"Failed to parse structured remote output: {stdout[:400]!r}")
    payload = stdout[start + len(JSON_START_MARKER) : end].strip()
    return json.loads(payload)


def build_bg_start_script(
    *,
    job_id: str,
    name: str,
    command: str,
    workdir: str = "/content",
) -> str:
    """Build remote Python code that spawns a detached shell job in its own process group."""
    return f'''
import json, os, shlex, subprocess, time

job_root = {JOB_ROOT!r}
job_id = {job_id!r}
name = {name!r}
workdir = {workdir!r}
command = {command!r}

job_dir = os.path.join(job_root, job_id)
os.makedirs(job_dir, exist_ok=True)
os.makedirs(workdir, exist_ok=True)

log_path = os.path.join(job_dir, "job.log")
rc_path = os.path.join(job_dir, "exit_code")
meta_path = os.path.join(job_dir, "meta.json")
runner_path = os.path.join(job_dir, "run.sh")

runner_script = (
    "#!/usr/bin/env bash\\n"
    "cd " + shlex.quote(workdir) + "\\n"
    + command + "\\n"
    "rc=$?\\n"
    "printf '%s' \\"$rc\\" > " + shlex.quote(rc_path) + "\\n"
    "exit $rc\\n"
)
with open(runner_path, "w", encoding="utf-8") as f:
    f.write(runner_script)
os.chmod(runner_path, 0o700)

log_f = open(log_path, "ab", buffering=0)
proc = subprocess.Popen(
    ["/bin/bash", runner_path],
    cwd=workdir,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
log_f.close()

meta = {{
    "job_id": job_id,
    "name": name,
    "pid": proc.pid,
    "pgid": proc.pid,
    "workdir": workdir,
    "log_path": log_path,
    "started_at": time.time(),
    "command_preview": command[:160],
}}
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f)

print({JSON_START_MARKER!r} + json.dumps(meta) + {JSON_END_MARKER!r})
'''


def build_bg_status_script(job_id: Optional[str] = None, tail: int = 40) -> str:
    """Build remote Python code to list background jobs or inspect one job + tail its log."""
    return f'''
import json, os, time

job_root = {JOB_ROOT!r}
target_id = {job_id!r}
tail_lines = {max(1, min(int(tail), 400))}

def _pid_alive(pid):
    try:
        pid = int(pid)
        if pid <= 1:
            return False
        os.kill(pid, 0)
        stat_path = f"/proc/{{pid}}/stat"
        if os.path.exists(stat_path):
            raw = open(stat_path, "r", encoding="utf-8", errors="ignore").read()
            rparen = raw.rfind(")")
            if rparen != -1:
                state = raw[rparen + 2 : rparen + 3]
                if state == "Z":
                    return False
        return True
    except Exception:
        return False

def _tail_file(path, n):
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-n:])
    except Exception as exc:
        return f"<log read error: {{exc}}>"

def _inspect(jid):
    jdir = os.path.join(job_root, jid)
    meta_path = os.path.join(jdir, "meta.json")
    if not os.path.exists(meta_path):
        return None
    meta = json.loads(open(meta_path, "r", encoding="utf-8").read())
    pid = meta.get("pid")
    alive = _pid_alive(pid)
    rc_path = os.path.join(jdir, "exit_code")
    exit_code = None
    if os.path.exists(rc_path):
        try:
            exit_code = int(open(rc_path, "r").read().strip())
        except Exception:
            exit_code = None
    status = "running" if alive else ("exited" if exit_code is not None else "stopped")
    log_path = meta.get("log_path", os.path.join(jdir, "job.log"))
    log_size = os.path.getsize(log_path) if os.path.exists(log_path) else 0
    return {{
        "job_id": jid,
        "name": meta.get("name", jid),
        "pid": pid,
        "status": status,
        "alive": alive,
        "exit_code": exit_code,
        "started_at": meta.get("started_at"),
        "uptime_seconds": round(max(0.0, time.time() - float(meta.get("started_at", time.time()))), 1),
        "workdir": meta.get("workdir"),
        "log_path": log_path,
        "log_bytes": log_size,
        "command_preview": meta.get("command_preview", ""),
    }}

out = {{}}
if target_id:
    info = _inspect(target_id)
    if info is None:
        out = {{"found": False, "job_id": target_id}}
    else:
        info["log_tail"] = _tail_file(info["log_path"], tail_lines)
        out = {{"found": True, "job": info}}
else:
    jobs = []
    if os.path.isdir(job_root):
        for entry in sorted(os.listdir(job_root)):
            info = _inspect(entry)
            if info:
                jobs.append(info)
    jobs.sort(key=lambda x: x.get("started_at") or 0, reverse=True)
    out = {{"jobs": jobs}}

print({JSON_START_MARKER!r} + json.dumps(out) + {JSON_END_MARKER!r})
'''


def build_bg_stop_script(job_id: str) -> str:
    """Build remote Python code that cleanly terminates a background job's process group."""
    return f'''
import json, os, signal, time

job_root = {JOB_ROOT!r}
target_id = {job_id!r}
meta_path = os.path.join(job_root, target_id, "meta.json")

if not os.path.exists(meta_path):
    out = {{"found": False, "job_id": target_id, "stopped": False}}
else:
    meta = json.loads(open(meta_path, "r", encoding="utf-8").read())
    pid = int(meta.get("pid", 0))
    stopped = False
    if pid > 1:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
                stopped = True
            except ProcessLookupError:
                stopped = True
                break
            except Exception:
                try:
                    os.kill(pid, sig)
                    stopped = True
                except ProcessLookupError:
                    stopped = True
                    break
                except Exception:
                    pass
            time.sleep(0.6)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
    out = {{"found": True, "job_id": target_id, "name": meta.get("name", target_id), "pid": pid, "stopped": stopped}}

print({JSON_START_MARKER!r} + json.dumps(out) + {JSON_END_MARKER!r})
'''


def build_telemetry_script() -> str:
    """Build a fast, read-only remote telemetry probe (GPU VRAM/util/temp, services, proxy stats, bg jobs)."""
    return f'''
import json, os, subprocess, urllib.request

result = {{"gpu": None, "services": [], "proxy_stats": None, "bg_jobs_running": 0, "bg_jobs_total": 0}}

# 1. GPU telemetry via nvidia-smi
try:
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
        stderr=subprocess.DEVNULL,
        timeout=5,
    ).decode("utf-8", errors="ignore").strip()
    if raw:
        parts = [p.strip() for p in raw.splitlines()[0].split(",")]
        if len(parts) >= 5:
            used_mib = float(parts[1])
            total_mib = float(parts[2])
            result["gpu"] = {{
                "name": parts[0],
                "vram_used_mib": int(used_mib),
                "vram_total_mib": int(total_mib),
                "vram_used_gb": round(used_mib / 1024.0, 2),
                "vram_total_gb": round(total_mib / 1024.0, 2),
                "vram_percent": round((used_mib / total_mib) * 100.0, 1) if total_mib > 0 else 0.0,
                "utilization_percent": int(float(parts[3])) if parts[3].replace(".", "", 1).isdigit() else None,
                "temperature_c": int(float(parts[4])) if parts[4].replace(".", "", 1).isdigit() else None,
            }}
except Exception:
    pass

# 2. Detect running LLM / Tunnel services via ps
try:
    ps_out = subprocess.check_output(["ps", "-eo", "pid,args"], stderr=subprocess.DEVNULL, timeout=4).decode("utf-8", errors="ignore")
    has_vllm = False
    has_proxy = False
    has_tunnel = False
    for line in ps_out.splitlines():
        if "<defunct>" in line:
            continue
        if "vllm serve" in line and not has_vllm:
            has_vllm = True
            result["services"].append({{"name": "vLLM", "port": 8000, "status": "running"}})
        elif "claude_proxy:app" in line and not has_proxy:
            has_proxy = True
            result["services"].append({{"name": "Claude Proxy", "port": 8001, "status": "running"}})
        elif "cloudflared tunnel" in line and not has_tunnel:
            has_tunnel = True
            result["services"].append({{"name": "Cloudflare Tunnel", "port": None, "status": "running"}})
except Exception:
    pass

# 3. Query local proxy stats if available (used for live request counter & idle watchdog renewal)
try:
    if os.path.exists("/content/vllm_api_key.txt"):
        api_key = open("/content/vllm_api_key.txt", "r", encoding="utf-8").read().strip()
        req = urllib.request.Request(
            "http://127.0.0.1:8001/__colab_stats",
            headers={{"x-api-key": api_key}},
        )
        with urllib.request.urlopen(req, timeout=2) as r:
            result["proxy_stats"] = json.loads(r.read().decode("utf-8"))
except Exception:
    pass

# 4. Count tracked background jobs
job_root = {JOB_ROOT!r}
if os.path.isdir(job_root):
    for jid in os.listdir(job_root):
        mp = os.path.join(job_root, jid, "meta.json")
        if not os.path.exists(mp):
            continue
        result["bg_jobs_total"] += 1
        try:
            pid = int(json.loads(open(mp).read()).get("pid", 0))
            if pid > 1:
                os.kill(pid, 0)
                st = open(f"/proc/{{pid}}/stat").read()
                rp = st.rfind(")")
                if rp == -1 or st[rp + 2 : rp + 3] != "Z":
                    result["bg_jobs_running"] += 1
        except Exception:
            pass

print({JSON_START_MARKER!r} + json.dumps(result) + {JSON_END_MARKER!r})
'''


def build_cleanup_processes_script() -> str:
    """Gracefully terminate managed background jobs, vLLM, claude_proxy, and cloudflared before unassign."""
    return f'''
import json, os, signal, subprocess

job_root = {JOB_ROOT!r}
killed = []

# 1. Stop tracked background jobs
if os.path.isdir(job_root):
    for jid in os.listdir(job_root):
        mp = os.path.join(job_root, jid, "meta.json")
        if not os.path.exists(mp):
            continue
        try:
            pid = int(json.loads(open(mp).read()).get("pid", 0))
            if pid > 1:
                os.killpg(pid, signal.SIGTERM)
                killed.append(f"job:{{jid}}({{pid}})")
        except Exception:
            pass

# 2. Stop known serving daemons
for pat in ("vllm serve", "claude_proxy:app", "cloudflared tunnel"):
    try:
        rc = subprocess.call(["pkill", "-TERM", "-f", pat], stderr=subprocess.DEVNULL)
        if rc == 0:
            killed.append(pat)
    except Exception:
        pass

print({JSON_START_MARKER!r} + json.dumps({{"cleaned": killed}}) + {JSON_END_MARKER!r})
'''
