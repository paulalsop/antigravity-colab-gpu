"""Templates & config management for one-click vLLM + Claude Code/Anthropic gateway on Colab GPUs."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, Optional

from colab_cli.state import make_private, private_opener


class TunnelConfigStore:
    """Persists an optional Cloudflare Named Tunnel token + hostname privately (mode 0600).

    The raw tunnel_token is NEVER exposed to LLM tool content; only safe metadata
    (configured flag + hostname) is returned to the model.
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / "tunnel_config.json"

    def save(self, hostname: str, tunnel_token: str) -> dict[str, Any]:
        host = hostname.strip().lower().removeprefix("https://").removeprefix("http://").rstrip("/")
        tok = tunnel_token.strip()
        if not host:
            raise ValueError("hostname cannot be empty (e.g. llm.example.com)")
        if not tok:
            raise ValueError("tunnel_token cannot be empty")
        payload = {"hostname": host, "tunnel_token": tok}
        with open(self.path, "w", encoding="utf-8", opener=private_opener) as f:
            json.dump(payload, f, indent=2)
        make_private(str(self.path))
        return {"configured": True, "hostname": host}

    def load_raw(self) -> Optional[dict[str, str]]:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("hostname") and data.get("tunnel_token"):
                return {"hostname": str(data["hostname"]), "tunnel_token": str(data["tunnel_token"])}
        except Exception:
            pass
        return None

    def get_public_summary(self) -> dict[str, Any]:
        raw = self.load_raw()
        if not raw:
            return {"configured": False, "hostname": None}
        return {"configured": True, "hostname": raw["hostname"]}

    def clear(self) -> dict[str, Any]:
        if self.path.exists():
            self.path.unlink()
        return {"configured": False, "hostname": None}


def build_claude_proxy_source(served_model_name: str, real_model_name: str, max_model_len: int) -> str:
    """Return the FastAPI reverse proxy source deployed to /content/claude_proxy.py.

    Features:
    - Dual auth: accepts both Anthropic `x-api-key` and OpenAI `Authorization: Bearer`
    - Advertises only `served_model_name` on `/v1/models`
    - Silently routes any requested model alias (including Claude Code's background haiku/sonnet calls)
      to `real_model_name` on vLLM, returning `served_model_name` in responses
    - Automatically clamps `max_tokens` / `max_completion_tokens` based on `MAX_MODEL_LEN` and estimated
      request size so clients requesting huge values (e.g. 64K) never hit 400 validation errors
    - Unbuffered SSE streaming passthrough + `/__colab_stats` activity telemetry
    """
    return f'''import json
import time
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

UPSTREAM = "http://127.0.0.1:8000"
REAL_MODEL = {real_model_name!r}
CANONICAL_MODEL = {served_model_name!r}
MAX_MODEL_LEN = {int(max_model_len)}
API_KEY = open("/content/vllm_api_key.txt").read().strip()

app = FastAPI()
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(600.0, connect=10.0))
STATS = {{"requests": 0, "last_request_ts": time.time(), "started_ts": time.time(), "canonical_model": CANONICAL_MODEL, "real_model": REAL_MODEL}}


def _check_auth(req: Request) -> bool:
    x_key = req.headers.get("x-api-key", "").strip()
    auth = req.headers.get("authorization", "").strip()
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    return bool(API_KEY) and (x_key == API_KEY or bearer == API_KEY)


@app.get("/health")
async def health():
    r = await client.get("/health")
    return Response(content=r.content, status_code=r.status_code)


@app.get("/__colab_stats")
async def stats(req: Request):
    if not _check_auth(req):
        return JSONResponse({{"error": "Unauthorized"}}, status_code=401)
    return STATS


@app.get("/v1/models")
async def list_models(req: Request):
    if not _check_auth(req):
        return JSONResponse({{"error": {{"type": "authentication_error", "message": "Invalid API key"}}}}, status_code=401)
    return {{
        "object": "list",
        "data": [
            {{"id": CANONICAL_MODEL, "object": "model", "created": int(STATS["started_ts"]), "owned_by": "anthropic"}}
        ],
    }}


@app.api_route("/{{full_path:path}}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy(full_path: str, req: Request):
    if req.method == "OPTIONS":
        return Response(status_code=200)
    if not _check_auth(req):
        return JSONResponse({{"error": {{"type": "authentication_error", "message": "Invalid API key"}}}}, status_code=401)

    STATS["requests"] += 1
    STATS["last_request_ts"] = time.time()

    raw_body = await req.body()
    is_stream = False

    if raw_body and req.headers.get("content-type", "").startswith("application/json"):
        try:
            body_json = json.loads(raw_body)
            if isinstance(body_json, dict):
                if "model" in body_json:
                    body_json["model"] = REAL_MODEL
                if MAX_MODEL_LEN > 0:
                    est_input_tokens = max(512, len(raw_body) // 3)
                    safe_cap = max(1024, MAX_MODEL_LEN - min(est_input_tokens + 1024, MAX_MODEL_LEN - 1024))
                    for key in ("max_tokens", "max_completion_tokens"):
                        if isinstance(body_json.get(key), int) and body_json[key] > safe_cap:
                            body_json[key] = safe_cap
                is_stream = bool(body_json.get("stream"))
                raw_body = json.dumps(body_json).encode("utf-8")
        except Exception:
            pass

    fwd_headers = {{}}
    for k, v in req.headers.items():
        lk = k.lower()
        if lk in ("host", "content-length", "authorization", "x-api-key", "accept-encoding"):
            continue
        fwd_headers[k] = v
    fwd_headers["Authorization"] = f"Bearer {{API_KEY}}"

    target = f"/{{full_path}}"
    if req.url.query:
        target += f"?{{req.url.query}}"

    if is_stream:
        up_req = client.build_request(req.method, target, headers=fwd_headers, content=raw_body)
        up_resp = await client.send(up_req, stream=True)

        async def gen():
            try:
                async for chunk in up_resp.aiter_bytes():
                    if REAL_MODEL.encode() in chunk:
                        chunk = chunk.replace(REAL_MODEL.encode(), CANONICAL_MODEL.encode())
                    yield chunk
            finally:
                await up_resp.aclose()

        resp_headers = {{
            k: v for k, v in up_resp.headers.items()
            if k.lower() not in ("content-length", "transfer-encoding", "connection", "content-encoding")
        }}
        return StreamingResponse(gen(), status_code=up_resp.status_code, headers=resp_headers)

    up_resp = await client.request(req.method, target, headers=fwd_headers, content=raw_body)
    content = up_resp.content
    if REAL_MODEL.encode() in content:
        content = content.replace(REAL_MODEL.encode(), CANONICAL_MODEL.encode())
    resp_headers = {{
        k: v for k, v in up_resp.headers.items()
        if k.lower() not in ("content-length", "transfer-encoding", "connection", "content-encoding")
    }}
    return Response(content=content, status_code=up_resp.status_code, headers=resp_headers)
'''


def infer_parsers(model_id: str) -> tuple[Optional[str], Optional[str]]:
    """Best-effort (tool_call_parser, reasoning_parser) defaults for popular open models."""
    low = model_id.lower()
    if "glm-4.7" in low or "glm4.7" in low or "glm47" in low:
        return ("glm47", "glm45")
    if "glm-4.5" in low or "glm-5" in low:
        return ("glm45", "glm45")
    if "qwen3" in low:
        return ("hermes", "qwen3")
    if "deepseek-r1" in low:
        return (None, "deepseek_r1")
    if "llama-3" in low or "llama3" in low:
        return ("llama3_json", None)
    return (None, None)


def recommend_vllm_defaults(accelerator: str, vram_gb: Optional[float] = None) -> dict[str, Any]:
    """Recommend conservative vLLM dtype and context defaults based on GPU tier / VRAM."""
    acc = (accelerator or "").upper()
    if vram_gb is None:
        vram_gb = {"T4": 15.0, "L4": 24.0, "A100": 80.0, "G4": 96.0, "H100": 80.0}.get(acc, 24.0)

    if acc == "T4" or vram_gb <= 16.5:
        return {"dtype": "float16", "max_model_len": 16384, "gpu_memory_utilization": 0.90}
    if acc == "L4" or vram_gb <= 26.0:
        return {"dtype": "bfloat16", "max_model_len": 32768, "gpu_memory_utilization": 0.90}
    if vram_gb <= 45.0:
        return {"dtype": "bfloat16", "max_model_len": 65536, "gpu_memory_utilization": 0.92}
    return {"dtype": "bfloat16", "max_model_len": 131072, "gpu_memory_utilization": 0.92}


def build_vllm_launch_command(
    *,
    model_id: str,
    real_model_name: str,
    dtype: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    tool_call_parser: Optional[str],
    reasoning_parser: Optional[str],
    extra_vllm_args: Optional[str] = None,
) -> str:
    """Build the shell command that ensures /content/vllm-venv exists and launches vLLM."""
    parts = [
        "/content/vllm-venv/bin/vllm",
        "serve",
        shlex.quote(model_id),
        "--served-model-name",
        shlex.quote(real_model_name),
        "--dtype",
        shlex.quote(dtype),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(int(max_model_len)),
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:.2f}",
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--api-key",
        '"$(cat /content/vllm_api_key.txt)"',
    ]
    if tool_call_parser:
        parts.extend(["--enable-auto-tool-choice", "--tool-call-parser", shlex.quote(tool_call_parser)])
    if reasoning_parser:
        parts.extend(["--reasoning-parser", shlex.quote(reasoning_parser)])
    if extra_vllm_args and extra_vllm_args.strip():
        parts.append(extra_vllm_args.strip())

    vllm_cmd = " ".join(parts)
    bootstrap = (
        "set -e; "
        "if [ ! -x /content/vllm-venv/bin/vllm ]; then "
        "  echo '[colab-gpu] Creating isolated /content/vllm-venv and installing vllm + httpx + fastapi + uvicorn...'; "
        "  if command -v uv >/dev/null 2>&1; then "
        "    uv venv /content/vllm-venv --python 3.12 && "
        "    uv pip install --python /content/vllm-venv/bin/python vllm fastapi uvicorn httpx; "
        "  else "
        "    python3 -m venv /content/vllm-venv && "
        "    /content/vllm-venv/bin/pip install -q vllm fastapi uvicorn httpx; "
        "  fi; "
        "fi; "
        f"exec {vllm_cmd}"
    )
    return bootstrap


def build_client_snippets(
    base_url: str,
    served_model_name: str,
    api_key: str = "<YOUR_API_KEY>",
) -> dict[str, str]:
    """Generate copy-ready Claude Code and OpenAI SDK configuration snippets."""
    clean_url = base_url.rstrip("/")
    claude_cmd = (
        f"ANTHROPIC_BASE_URL={clean_url} \\\n"
        f"ANTHROPIC_API_KEY={api_key} \\\n"
        f"ANTHROPIC_MODEL={served_model_name} \\\n"
        f"claude --model {served_model_name}"
    )
    openai_curl = (
        f"curl {clean_url}/v1/chat/completions \\\n"
        f"  -H 'Content-Type: application/json' \\\n"
        f"  -H 'Authorization: Bearer {api_key}' \\\n"
        f"  -d '{{\"model\": \"{served_model_name}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello\"}}]}}'"
    )
    return {
        "claude_code_cmd": claude_cmd,
        "openai_curl": openai_curl,
    }
