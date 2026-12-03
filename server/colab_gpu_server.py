#!/usr/bin/env python3
"""Colab GPU MCP App Server for Antigravity.

Provides:
- One-click browser OAuth 2.0 login (localhost loopback + remote copy-paste fallback)
- Live Google Colab Compute Units (CCU) balance and hourly burn-rate monitoring
- Provisioning, reusing, restarting, and terminating CPU/GPU/TPU runtimes
  (CPU, T4, L4, A100, G4 RTX PRO 6000 96GB, H100, TPU v5e-1, TPU v6e-1)
- Stateful remote Python / shell execution on the Colab Jupyter kernel
- File listing, upload, download, and deletion via Jupyter Contents API
- Interactive MCP App UI (ui://colab-gpu/app.html) for inline, side pane, and global sidebar
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import html as html_mod
import json
import logging
import os
import secrets
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import resources as importlib_resources
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import requests
from google.auth.transport.requests import AuthorizedSession, Request as GoogleAuthRequest
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from mcp import types
from mcp.server.mcpserver import MCPServer

from colab_cli.auth import (
    KEYRING_SERVICE_NAME,
    KEYRING_USERNAME,
    PUBLIC_SCOPES,
    REMOTE_REDIRECT_URI,
)
from colab_cli.client import (
    Accelerator,
    Client as ColabApiClient,
    ColabRequestError,
    HIGH_MEM_ONLY_ACCELERATORS,
    PostAssignmentResponse,
    Prod,
    RuntimeProxyInfo,
    Shape,
    TooManyAssignmentsError,
    Variant,
    resolve_assign_shape,
    shape_display_label,
)
from colab_cli.contents import ContentsClient
from colab_cli.runtime import ColabRuntime
from colab_cli.state import SessionState, StateStore, make_private, private_opener
from colab_cli.utils import get_status_code, is_terminal_error

# Keep stdout strictly clean for MCP JSON-RPC stdio transport.
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [colab-gpu-mcp] %(levelname)s: %(message)s",
)
logger = logging.getLogger("colab-gpu-mcp")

APP_URI = "ui://colab-gpu/app.html"
TOKEN_REFRESH_MARGIN = timedelta(minutes=5)
MAX_OUTPUT_CHARS = 120_000  # Keep CallToolResult comfortably below 1 MiB trajectory cap.

HARDWARE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "T4",
        "label": "NVIDIA T4",
        "vram": "16 GB",
        "kind": "GPU",
        "est_cu_per_hr": "~1.1",
        "supports_high_mem": True,
        "tier": "Standard",
    },
    {
        "id": "L4",
        "label": "NVIDIA L4",
        "vram": "24 GB",
        "kind": "GPU",
        "est_cu_per_hr": "~1.7",
        "supports_high_mem": False,
        "tier": "Pro / Ultra",
    },
    {
        "id": "A100",
        "label": "NVIDIA A100",
        "vram": "40 / 80 GB",
        "kind": "GPU",
        "est_cu_per_hr": "~5.4 – 8.5",
        "supports_high_mem": True,
        "tier": "Pro / Ultra",
    },
    {
        "id": "G4",
        "label": "RTX PRO 6000 (G4)",
        "vram": "96 GB Blackwell",
        "kind": "GPU",
        "est_cu_per_hr": "~9.0 – 10.1",
        "supports_high_mem": True,
        "tier": "Pro+ / Ultra",
    },
    {
        "id": "H100",
        "label": "NVIDIA H100",
        "vram": "80 GB",
        "kind": "GPU",
        "est_cu_per_hr": "~18.0+",
        "supports_high_mem": True,
        "tier": "Pro+ / Ultra",
    },
    {
        "id": "V5E1",
        "label": "Google TPU v5e-1",
        "vram": "16 GB HBM",
        "kind": "TPU",
        "est_cu_per_hr": "~2.9",
        "supports_high_mem": False,
        "tier": "Pro / Ultra",
    },
    {
        "id": "V6E1",
        "label": "Google TPU v6e-1",
        "vram": "32 GB HBM",
        "kind": "TPU",
        "est_cu_per_hr": "~4.1",
        "supports_high_mem": False,
        "tier": "Pro+ / Ultra",
    },
    {
        "id": "CPU",
        "label": "CPU Runtime",
        "vram": "No GPU",
        "kind": "CPU",
        "est_cu_per_hr": "~0.1",
        "supports_high_mem": True,
        "tier": "All",
    },
]

GPU_MAP: dict[str, Accelerator] = {
    "t4": Accelerator.T4,
    "l4": Accelerator.L4,
    "a100": Accelerator.A100,
    "g4": Accelerator.G4,
    "rtx": Accelerator.G4,
    "rtx6000": Accelerator.G4,
    "h100": Accelerator.H100,
}

TPU_MAP: dict[str, Accelerator] = {
    "v5e1": Accelerator.V5E1,
    "v5e": Accelerator.V5E1,
    "v6e1": Accelerator.V6E1,
    "v6e": Accelerator.V6E1,
}


def resolve_hardware(accelerator: str, high_mem: bool = False) -> tuple[Variant, Accelerator, Optional[Shape]]:
    key = (accelerator or "T4").strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    if key in ("cpu", "none", "default"):
        variant = Variant.DEFAULT
        acc = Accelerator.NONE
    elif key in GPU_MAP:
        variant = Variant.GPU
        acc = GPU_MAP[key]
    elif key in TPU_MAP:
        variant = Variant.TPU
        acc = TPU_MAP[key]
    else:
        supported = ", ".join(item["id"] for item in HARDWARE_CATALOG)
        raise ValueError(f"Unsupported accelerator '{accelerator}'. Supported: {supported}")
    shape = resolve_assign_shape(acc, high_mem=high_mem)
    return variant, acc, shape


@dataclass
class PendingOAuthSession:
    method: str  # "loopback" | "remote"
    auth_url: str
    state_token: str
    flow: InstalledAppFlow
    created_at: float = field(default_factory=time.time)
    status: str = "pending"  # "pending" | "completed" | "error" | "expired"
    error: Optional[str] = None
    server: Optional[HTTPServer] = None
    thread: Optional[threading.Thread] = None

    def close_server(self) -> None:
        srv = self.server
        self.server = None
        if srv is not None:
            with contextlib.suppress(Exception):
                srv.shutdown()
            with contextlib.suppress(Exception):
                srv.server_close()


class AuthManager:
    """Manages Google OAuth 2.0 credentials for Colab without leaking secrets."""

    def __init__(self, data_dir: Path, oauth_config_path: Optional[str] = None) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.token_path = self.data_dir / "oauth_token.json"
        self.profile_path = self.data_dir / "profile.json"
        self.oauth_config_path = oauth_config_path or os.path.expanduser("~/.colab-cli-oauth-config.json")
        self._lock = threading.RLock()
        self._pending: Optional[PendingOAuthSession] = None

    def _load_client_config(self) -> dict[str, Any]:
        if self.oauth_config_path and os.path.exists(self.oauth_config_path):
            with open(self.oauth_config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        config_res = importlib_resources.files("colab_cli").joinpath("oauth_config.json")
        return json.loads(config_res.read_text(encoding="utf-8"))

    def _save_credentials(self, creds: Credentials) -> None:
        raw = creds.to_json()
        with open(self.token_path, "w", encoding="utf-8", opener=private_opener) as f:
            f.write(raw)
        make_private(str(self.token_path))
        # Also best-effort sync to colab-cli keyring so CLI & MCP share login.
        try:
            import keyring

            keyring.set_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME, raw)
        except Exception as exc:
            logger.debug("Optional keyring sync skipped: %s", exc)

    def _load_credentials_raw(self) -> Optional[Credentials]:
        # 1. Prefer plugin-local token file (fast, non-blocking, mode 0600).
        if self.token_path.exists():
            try:
                data = json.loads(self.token_path.read_text(encoding="utf-8"))
                return Credentials.from_authorized_user_info(data, PUBLIC_SCOPES)
            except Exception as exc:
                logger.warning("Failed to read stored OAuth token: %s", exc)

        # 2. Fall back to importing an existing google-colab-cli keyring token.
        try:
            import keyring

            token_json = keyring.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
            if token_json:
                creds = Credentials.from_authorized_user_info(json.loads(token_json), PUBLIC_SCOPES)
                self._save_credentials(creds)
                return creds
        except Exception as exc:
            logger.debug("Keyring lookup skipped: %s", exc)

        return None

    def get_valid_credentials(self) -> Optional[Credentials]:
        with self._lock:
            creds = self._load_credentials_raw()
            if creds is None:
                return None
            if creds.valid:
                return creds
            if creds.expired and creds.refresh_token:
                try:
                    creds.refresh(GoogleAuthRequest())
                    self._save_credentials(creds)
                    return creds
                except Exception as exc:
                    logger.warning("OAuth token refresh failed: %s", exc)
                    return None
            return None

    def _fetch_and_cache_profile(self, creds: Credentials) -> dict[str, Any]:
        profile: dict[str, Any] = {}
        try:
            resp = requests.get(
                "https://www.googleapis.com/oauth2/v2/userinfo",
                headers={"Authorization": f"Bearer {creds.token}"},
                timeout=10,
            )
            if resp.ok:
                payload = resp.json()
                profile = {
                    "email": payload.get("email"),
                    "name": payload.get("name"),
                    "picture": payload.get("picture"),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                with open(self.profile_path, "w", encoding="utf-8", opener=private_opener) as f:
                    json.dump(profile, f, indent=2)
                make_private(str(self.profile_path))
        except Exception as exc:
            logger.debug("Profile fetch skipped: %s", exc)
        return profile

    def get_cached_profile(self, creds: Optional[Credentials] = None) -> dict[str, Any]:
        if self.profile_path.exists():
            try:
                data = json.loads(self.profile_path.read_text(encoding="utf-8"))
                if data.get("email"):
                    return data
            except Exception:
                pass
        if creds is not None and creds.valid:
            return self._fetch_and_cache_profile(creds)
        return {}

    def get_auth_summary(self) -> dict[str, Any]:
        with self._lock:
            creds = self.get_valid_credentials()
            pending_info = self._pending_summary_locked()
            if creds is None:
                return {
                    "authenticated": False,
                    "email": None,
                    "name": None,
                    "pending_login": pending_info,
                }
            profile = self.get_cached_profile(creds)
            expiry_str = creds.expiry.replace(tzinfo=timezone.utc).isoformat() if creds.expiry else None
            return {
                "authenticated": True,
                "email": profile.get("email") or "Google Account",
                "name": profile.get("name"),
                "token_expiry": expiry_str,
                "pending_login": pending_info,
            }

    def _pending_summary_locked(self) -> Optional[dict[str, Any]]:
        p = self._pending
        if p is None:
            return None
        if p.status == "pending" and (time.time() - p.created_at) > 600:
            p.status = "expired"
            p.error = "Login link expired after 10 minutes. Start a new login."
            p.close_server()
        return {
            "method": p.method,
            "status": p.status,
            "auth_url": p.auth_url if p.status == "pending" else None,
            "error": p.error,
        }

    def start_login(self, method: str = "loopback") -> dict[str, Any]:
        """Start a browser-based OAuth login session and return the Google sign-in URL."""
        normalized = (method or "loopback").strip().lower()
        if normalized not in ("loopback", "remote"):
            raise ValueError("method must be 'loopback' or 'remote'")

        with self._lock:
            # Close any stale pending loopback server first.
            if self._pending is not None:
                self._pending.close_server()
                self._pending = None

            client_config = self._load_client_config()
            state_token = secrets.token_urlsafe(24)

            if normalized == "remote":
                flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
                flow.redirect_uri = REMOTE_REDIRECT_URI
                auth_url, _ = flow.authorization_url(
                    access_type="offline",
                    prompt="consent",
                    token_usage="remote",
                    state=state_token,
                )
                self._pending = PendingOAuthSession(
                    method="remote",
                    auth_url=auth_url,
                    state_token=state_token,
                    flow=flow,
                )
                return {
                    "method": "remote",
                    "status": "pending",
                    "auth_url": auth_url,
                    "instructions": (
                        "Open the link in your browser, approve Google Colab access, "
                        "copy the authorization code displayed by Google, and paste it back."
                    ),
                }

            # Loopback mode: spin up a temporary localhost HTTP server on an ephemeral port.
            flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
            pending_holder: dict[str, PendingOAuthSession] = {}
            auth_manager = self

            class OAuthCallbackHandler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    logger.debug("OAuth callback: " + format, *args)

                def _send_html(self, status_code: int, title: str, body: str, ok: bool) -> None:
                    accent = "#16a34a" if ok else "#dc2626"
                    icon = "&#10003;" if ok else "&#10007;"
                    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html_mod.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #0f172a; color: #f8fafc; display: grid; place-items: center;
         min-height: 100vh; margin: 0; padding: 24px; }}
  .card {{ max-width: 460px; width: 100%; background: #1e293b; border: 1px solid #334155;
          border-radius: 16px; padding: 32px; text-align: center; box-shadow: 0 20px 50px rgba(0,0,0,.35); }}
  .badge {{ width: 56px; height: 56px; border-radius: 999px; background: {accent}; color: #fff;
           display: inline-grid; place-items: center; font-size: 28px; font-weight: 700; margin-bottom: 16px; }}
  h1 {{ font-size: 20px; margin: 0 0 10px; }}
  p {{ color: #cbd5e1; font-size: 14px; line-height: 1.6; margin: 0; }}
</style>
</head>
<body>
  <div class="card">
    <div class="badge">{icon}</div>
    <h1>{html_mod.escape(title)}</h1>
    <p>{html_mod.escape(body)}</p>
  </div>
</body>
</html>"""
                    encoded = page.encode("utf-8")
                    self.send_response(status_code)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)

                def do_GET(self) -> None:  # noqa: N802
                    parsed = urlparse(self.path)
                    if parsed.path not in ("/", "/callback"):
                        self.send_response(404)
                        self.end_headers()
                        return

                    qs = parse_qs(parsed.query)
                    pending = pending_holder.get("session")
                    if pending is None:
                        self._send_html(400, "登录会话无效", "未找到待完成的登录会话，请返回 Antigravity 重试。", False)
                        return

                    if "error" in qs:
                        err = qs["error"][0]
                        pending.status = "error"
                        pending.error = f"Google OAuth error: {err}"
                        self._send_html(400, "授权已取消或失败", f"Google 返回错误：{err}。你可以关闭此页面。", False)
                        threading.Thread(target=pending.close_server, daemon=True).start()
                        return

                    got_state = (qs.get("state") or [""])[0]
                    code = (qs.get("code") or [""])[0]
                    if not code or got_state != pending.state_token:
                        pending.status = "error"
                        pending.error = "OAuth state mismatch or missing authorization code."
                        self._send_html(400, "安全校验未通过", "State 校验失败或缺少授权码，请返回 Antigravity 重新发起登录。", False)
                        threading.Thread(target=pending.close_server, daemon=True).start()
                        return

                    try:
                        # Google may grant additional/reordered scopes; relax scope check cleanly.
                        os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
                        pending.flow.fetch_token(code=code)
                        creds = pending.flow.credentials
                        with auth_manager._lock:
                            auth_manager._save_credentials(creds)
                            profile = auth_manager._fetch_and_cache_profile(creds)
                            pending.status = "completed"
                            pending.error = None
                        email = profile.get("email") or "Google Account"
                        self._send_html(
                            200,
                            "Google Colab 登录成功",
                            f"已绑定账号 {email}。现在可以关闭此网页并返回 Antigravity 调用 GPU 资源。",
                            True,
                        )
                    except Exception as exc:
                        logger.exception("Failed exchanging OAuth code")
                        pending.status = "error"
                        pending.error = str(exc)
                        self._send_html(
                            500,
                            "换取登录凭证失败",
                            f"错误详情：{exc}。请返回 Antigravity 重试或改用远程授权码模式。",
                            False,
                        )
                    finally:
                        threading.Thread(target=pending.close_server, daemon=True).start()

            try:
                httpd = HTTPServer(("127.0.0.1", 0), OAuthCallbackHandler)
                httpd.timeout = 1.0
                port = httpd.server_address[1]
            except OSError as exc:
                logger.warning("Failed to bind localhost loopback port (%s); falling back to remote flow", exc)
                return self.start_login(method="remote")

            flow.redirect_uri = f"http://localhost:{port}/"
            auth_url, _ = flow.authorization_url(
                access_type="offline",
                prompt="consent",
                state=state_token,
            )

            pending = PendingOAuthSession(
                method="loopback",
                auth_url=auth_url,
                state_token=state_token,
                flow=flow,
                server=httpd,
            )
            pending_holder["session"] = pending

            def serve_until_done() -> None:
                deadline = time.time() + 600
                try:
                    while pending.server is not None and pending.status == "pending" and time.time() < deadline:
                        httpd.handle_request()
                except Exception as exc:
                    logger.debug("OAuth callback server loop exited: %s", exc)
                finally:
                    if pending.status == "pending":
                        pending.status = "expired"
                        pending.error = "Login timed out after 10 minutes."
                    pending.close_server()

            thread = threading.Thread(target=serve_until_done, daemon=True)
            pending.thread = thread
            thread.start()
            self._pending = pending

            return {
                "method": "loopback",
                "status": "pending",
                "auth_url": auth_url,
                "callback_port": port,
                "instructions": (
                    "Open the link in your browser and sign in with your Google AI Ultra account. "
                    "After clicking Allow, login completes automatically."
                ),
            }

    def complete_remote_login(self, code: str) -> dict[str, Any]:
        cleaned = (code or "").strip()
        if not cleaned:
            raise ValueError("Authorization code cannot be empty.")

        with self._lock:
            pending = self._pending
            if pending is None or pending.method != "remote" or pending.status != "pending":
                raise RuntimeError("No active remote login session. Start a remote login first.")
            try:
                os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
                pending.flow.fetch_token(code=cleaned)
                creds = pending.flow.credentials
                self._save_credentials(creds)
                profile = self._fetch_and_cache_profile(creds)
                pending.status = "completed"
                pending.error = None
                return {
                    "authenticated": True,
                    "email": profile.get("email") or "Google Account",
                    "name": profile.get("name"),
                }
            except Exception as exc:
                pending.status = "error"
                pending.error = str(exc)
                raise

    def logout(self, clear_keyring: bool = False) -> None:
        with self._lock:
            if self._pending is not None:
                self._pending.close_server()
                self._pending = None
            for path in (self.token_path, self.profile_path):
                with contextlib.suppress(OSError):
                    if path.exists():
                        path.unlink()
            if clear_keyring:
                try:
                    import keyring

                    keyring.delete_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
                except Exception:
                    pass


class ColabManager:
    """Thread-safe wrapper over google-colab-cli's official Colab backend."""

    def __init__(self, data_dir: Path, auth: AuthManager) -> None:
        self.data_dir = data_dir
        self.auth = auth
        self.store = StateStore(str(self.data_dir / "sessions.json"))
        self.outputs_dir = self.data_dir / "outputs"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _get_client(self) -> ColabApiClient:
        creds = self.auth.get_valid_credentials()
        if creds is None:
            raise PermissionError(
                "Not signed in to Google Colab. Call colab_login or open_colab_gpu and sign in via browser first."
            )
        return ColabApiClient(Prod(), AuthorizedSession(creds))

    def _apply_proxy(self, state: SessionState, info: RuntimeProxyInfo) -> None:
        state.token = info.token
        state.url = info.url
        state.token_expires_at = info.expires_at()

    def sync_and_snapshot(self) -> dict[str, Any]:
        """Return complete dashboard state (safe for both model and UI)."""
        auth_summary = self.auth.get_auth_summary()
        if not auth_summary["authenticated"]:
            return {
                "auth": auth_summary,
                "usage": None,
                "runtimes": [],
                "hardware_catalog": HARDWARE_CATALOG,
            }

        client = self._get_client()
        usage_dict: Optional[dict[str, Any]] = None
        usage_error: Optional[str] = None
        try:
            usage = client.get_consumption_user_info()
            usage_dict = {
                "balance_cu": round(float(usage.paid_compute_units_balance), 2),
                "rate_cu_per_hr": round(float(usage.consumption_rate_hourly), 2),
                "assignments_count": int(usage.assignments_count),
            }
        except Exception as exc:
            logger.warning("Failed to fetch CCU info: %s", exc)
            usage_error = str(exc)

        assignments = client.list_assignments()
        by_endpoint = {a.endpoint: a for a in assignments}

        local_sessions = self.store.list()
        for name, s in list(local_sessions.items()):
            if s.endpoint not in by_endpoint:
                self.store.remove(name)
                del local_sessions[name]
            else:
                self._apply_proxy(s, by_endpoint[s.endpoint].runtime_proxy_info)
                self.store.add(s)

        name_by_endpoint = {s.endpoint: s.name for s in local_sessions.values()}
        runtimes_out: list[dict[str, Any]] = []
        for a in assignments:
            name = name_by_endpoint.get(a.endpoint)
            s = local_sessions.get(name) if name else None
            acc_val = a.accelerator.value
            hardware = "CPU" if acc_val == "NONE" else acc_val
            runtimes_out.append(
                {
                    "name": name or f"ext-{a.endpoint[-6:]}",
                    "managed": bool(name),
                    "endpoint": a.endpoint,
                    "accelerator": hardware,
                    "variant": a.variant.name,
                    "shape": shape_display_label(a.machine_shape.name),
                    "status": f"BUSY ({s.running})" if (s and s.running) else "IDLE",
                    "kernel_id": s.kernel_id if s else None,
                    "last_execution": list(s.last_execution) if (s and s.last_execution) else None,
                }
            )

        return {
            "auth": auth_summary,
            "usage": usage_dict,
            "usage_error": usage_error,
            "runtimes": runtimes_out,
            "hardware_catalog": HARDWARE_CATALOG,
        }

    def _adopt_or_get_session(self, session_name: Optional[str]) -> SessionState:
        client = self._get_client()
        assignments = client.list_assignments()
        by_endpoint = {a.endpoint: a for a in assignments}

        local_sessions = self.store.list()
        # Prune dead local entries & refresh proxy tokens.
        for name, s in list(local_sessions.items()):
            if s.endpoint not in by_endpoint:
                self.store.remove(name)
                del local_sessions[name]
            elif (
                not s.token_expires_at
                or s.token_expires_at - datetime.now(timezone.utc) <= TOKEN_REFRESH_MARGIN
            ):
                self._apply_proxy(s, by_endpoint[s.endpoint].runtime_proxy_info)
                self.store.add(s)

        # Adopt any orphaned server-side assignment so user/agent can target it.
        tracked_endpoints = {s.endpoint for s in local_sessions.values()}
        for a in assignments:
            if a.endpoint not in tracked_endpoints:
                adopted_name = f"ext-{a.endpoint[-6:]}"
                adopted = SessionState(
                    name=adopted_name,
                    token=a.runtime_proxy_info.token,
                    url=a.runtime_proxy_info.url,
                    endpoint=a.endpoint,
                    token_expires_at=a.runtime_proxy_info.expires_at(),
                    variant=a.variant.name,
                    accelerator=a.accelerator.value,
                    machine_shape=a.machine_shape.name,
                )
                self.store.add(adopted)
                local_sessions[adopted_name] = adopted

        if session_name:
            if session_name in local_sessions:
                return local_sessions[session_name]
            # Also match by endpoint ID.
            for s in local_sessions.values():
                if s.endpoint == session_name:
                    return s
            available = ", ".join(local_sessions.keys()) or "(none)"
            raise LookupError(f"Runtime '{session_name}' not found. Active runtimes: {available}")

        if not local_sessions:
            raise LookupError("No active Colab runtimes. Call colab_start_gpu first.")
        if len(local_sessions) == 1:
            return next(iter(local_sessions.values()))
        names = ", ".join(local_sessions.keys())
        raise ValueError(f"Multiple active runtimes ({names}). Please specify session_name.")

    def start_runtime(
        self,
        accelerator: str = "T4",
        session_name: Optional[str] = None,
        high_mem: bool = False,
        reuse_existing: bool = True,
    ) -> dict[str, Any]:
        variant, acc, shape = resolve_hardware(accelerator, high_mem=high_mem)
        client = self._get_client()

        # Check existing assignments first so we can reuse and save Compute Units!
        if reuse_existing:
            snapshot = self.sync_and_snapshot()
            desired_hw = "CPU" if acc == Accelerator.NONE else acc.value
            for rt in snapshot["runtimes"]:
                if session_name and rt["name"] != session_name:
                    continue
                if rt["accelerator"] == desired_hw:
                    return {
                        "reused": True,
                        "runtime": rt,
                        "usage": snapshot.get("usage"),
                        "note": f"Reused active {desired_hw} runtime '{rt['name']}' to save Compute Units.",
                    }

        name = (session_name or f"{acc.value.lower()}-{uuid.uuid4().hex[:4]}").strip()
        # Keep total retry budget comfortably below typical 3-minute MCP tool timeouts.
        os.environ.setdefault("COLAB_CLI_ASSIGN_RETRIES", "1")
        os.environ.setdefault("COLAB_CLI_RETRY_BACKOFF", "5")
        os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "45")
        try:
            res = client.assign(
                uuid.uuid4(),
                variant=variant,
                accelerator=acc,
                shape=shape,
            )
        except TooManyAssignmentsError as exc:
            raise RuntimeError(
                f"Colab refused allocation for {acc.value} (HTTP 412: too many active sessions or temporary capacity limit). "
                "Stop an unused runtime with colab_stop_gpu or try another accelerator."
            ) from exc
        except ColabRequestError as exc:
            code = get_status_code(exc)
            if code == 400 and acc != Accelerator.NONE:
                raise RuntimeError(
                    f"Colab rejected accelerator '{acc.value}' (HTTP 400). "
                    "Your account may lack quota/entitlement or this GPU is currently unavailable. "
                    "Try another accelerator such as L4, T4, A100, or G4."
                ) from exc
            if code in (502, 503, 504):
                raise RuntimeError(
                    f"Colab gateway returned HTTP {code} (Service Unavailable) while allocating '{acc.value}'. "
                    "This is a known upstream Colab /tun/m/assign capacity or 30s gateway timeout issue "
                    "(see googlecolab/google-colab-cli#292). Workarounds: "
                    "(1) try 'T4' or another accelerator, or "
                    "(2) connect a GPU runtime in https://colab.research.google.com and call colab_status — "
                    "this plugin automatically adopts active web runtimes."
                ) from exc
            raise RuntimeError(f"Colab API error ({code}): {exc}") from exc

        if isinstance(res, PostAssignmentResponse):
            proxy_info = res.runtime_proxy_info
            endpoint = res.endpoint
        else:
            proxy_info = res.runtime_proxy_info
            endpoint = res.endpoint

        s = SessionState(
            name=name,
            token=proxy_info.token,
            url=proxy_info.url,
            endpoint=endpoint,
            token_expires_at=proxy_info.expires_at(),
            variant=variant.value,
            accelerator=acc.value,
            machine_shape=Shape.HIGH_RAM.name if shape == Shape.HIGH_RAM else Shape.STANDARD.name,
        )
        self.store.add(s)

        note = None
        if high_mem and acc in HIGH_MEM_ONLY_ACCELERATORS:
            note = f"{acc.value} only has a single default high-memory shape; high_mem flag ignored."

        snapshot = self.sync_and_snapshot()
        created_rt = next((r for r in snapshot["runtimes"] if r["endpoint"] == endpoint), None)
        return {
            "reused": False,
            "runtime": created_rt
            or {
                "name": name,
                "managed": True,
                "endpoint": endpoint,
                "accelerator": "CPU" if acc == Accelerator.NONE else acc.value,
                "variant": variant.value,
                "shape": shape_display_label(s.machine_shape),
                "status": "IDLE",
            },
            "usage": snapshot.get("usage"),
            "note": note,
        }

    def stop_runtime(
        self,
        session_name: Optional[str] = None,
        endpoint: Optional[str] = None,
        stop_all: bool = False,
    ) -> dict[str, Any]:
        client = self._get_client()
        snapshot = self.sync_and_snapshot()
        runtimes = snapshot["runtimes"]
        if not runtimes:
            return {"stopped": [], "message": "No active runtimes to stop.", "usage": snapshot.get("usage")}

        targets: list[dict[str, Any]] = []
        if stop_all:
            targets = list(runtimes)
        elif endpoint:
            targets = [r for r in runtimes if r["endpoint"] == endpoint]
        elif session_name:
            targets = [r for r in runtimes if r["name"] == session_name or r["endpoint"] == session_name]
        elif len(runtimes) == 1:
            targets = [runtimes[0]]
        else:
            names = ", ".join(r["name"] for r in runtimes)
            raise ValueError(
                f"Multiple active runtimes ({names}). Pass session_name, endpoint, or stop_all=True."
            )

        if not targets:
            raise LookupError("No matching active runtime found.")

        stopped: list[dict[str, Any]] = []
        for rt in targets:
            s = self.store.get(rt["name"])
            if s:
                try:
                    runtime = ColabRuntime(s.url, s.token, kernel_id=s.kernel_id)
                    runtime.stop(shutdown_kernel=True)
                except Exception:
                    pass
            client.unassign(rt["endpoint"])
            self.store.remove(rt["name"])
            stopped.append(rt)

        after = self.sync_and_snapshot()
        return {
            "stopped": stopped,
            "remaining_runtimes": after["runtimes"],
            "usage": after.get("usage"),
        }

    def restart_kernel(self, session_name: Optional[str] = None) -> dict[str, Any]:
        s = self._adopt_or_get_session(session_name)

        def on_kid(kid: str) -> None:
            s.kernel_id = kid
            self.store.add(s)

        def on_sid(sid: str) -> None:
            s.session_id = sid
            self.store.add(s)

        runtime = ColabRuntime(
            s.url,
            s.token,
            kernel_id=s.kernel_id,
            session_id=s.session_id,
            on_kernel_started=on_kid,
            on_session_started=on_sid,
        )
        try:
            runtime.restart(timeout=60.0)
        finally:
            runtime.stop()
        return {"session_name": s.name, "restarted": True}

    def execute_code(
        self,
        code: str,
        session_name: Optional[str] = None,
        timeout: float = 120.0,
        env: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        if not code or not code.strip():
            raise ValueError("code cannot be empty.")

        s = self._adopt_or_get_session(session_name)

        def on_kid(kid: str) -> None:
            s.kernel_id = kid
            self.store.add(s)

        def on_sid(sid: str) -> None:
            s.session_id = sid
            self.store.add(s)

        runtime = ColabRuntime(
            s.url,
            s.token,
            kernel_id=s.kernel_id,
            session_id=s.session_id,
            on_kernel_started=on_kid,
            on_session_started=on_sid,
        )

        # Ensure standard Colab working directory exists.
        try:
            runtime.execute_code(
                "import os; os.makedirs('/content', exist_ok=True); os.chdir('/content')",
                timeout=30.0,
            )
        except Exception as exc:
            runtime.stop()
            if is_terminal_error(exc):
                self.store.remove(s.name)
                raise RuntimeError(
                    f"Runtime '{s.name}' is no longer reachable (expired or reclaimed). "
                    "Start a new runtime with colab_start_gpu."
                ) from exc
            raise

        prelude = ""
        if env:
            lines = ["import os"] + [f"os.environ[{k!r}] = {str(v)!r}" for k, v in env.items()]
            prelude = "\n".join(lines) + "\n"

        started = time.monotonic()
        s.running = "mcp_execute"
        s.last_execution = (
            "mcp_execute",
            None,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.store.add(s)

        try:
            raw_outputs = runtime.execute_code(prelude + code, timeout=timeout)
        finally:
            s.running = None
            self.store.add(s)
            runtime.stop()

        elapsed_ms = int((time.monotonic() - started) * 1000)

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        result_parts: list[str] = []
        errors: list[dict[str, Any]] = []
        saved_images: list[str] = []

        def _as_str(val: Any) -> str:
            if isinstance(val, list):
                return "".join(str(x) for x in val)
            return str(val)

        def _extract_display_text(data: dict[str, Any]) -> Optional[str]:
            if data.get("text/markdown"):
                return _as_str(data["text/markdown"]).strip()
            if data.get("text/plain"):
                return _as_str(data["text/plain"]).strip()
            if data.get("text/html"):
                html_str = _as_str(data["text/html"])
                try:
                    import html2text

                    return html2text.html2text(html_str).strip()
                except Exception:
                    return html_str.strip()
            return None

        for out in raw_outputs:
            otype = out.get("output_type")
            if otype == "stream":
                text = _as_str(out.get("text", ""))
                if out.get("name") == "stderr":
                    stderr_parts.append(text)
                else:
                    stdout_parts.append(text)
            elif "data" in out:
                data = out["data"]
                rendered = _extract_display_text(data)
                if rendered:
                    result_parts.append(rendered)
                for mime, ext in (("image/png", "png"), ("image/jpeg", "jpg")):
                    if mime in data and data[mime]:
                        img_name = f"colab_{s.name}_{int(time.time())}_{uuid.uuid4().hex[:6]}.{ext}"
                        img_path = self.outputs_dir / img_name
                        try:
                            img_path.write_bytes(base64.b64decode(_as_str(data[mime])))
                            saved_images.append(str(img_path))
                        except Exception as exc:
                            logger.warning("Failed saving display image: %s", exc)
            elif otype == "error":
                errors.append(
                    {
                        "ename": out.get("ename", "Error"),
                        "evalue": out.get("evalue", ""),
                        "traceback": out.get("traceback", []),
                    }
                )

        stdout = "".join(stdout_parts)
        stderr = "".join(stderr_parts)
        result_text = "\n".join(result_parts)
        truncated = False

        if len(stdout) > MAX_OUTPUT_CHARS:
            stdout = stdout[:MAX_OUTPUT_CHARS] + "\n... [stdout truncated]"
            truncated = True
        if len(stderr) > MAX_OUTPUT_CHARS:
            stderr = stderr[:MAX_OUTPUT_CHARS] + "\n... [stderr truncated]"
            truncated = True

        return {
            "session_name": s.name,
            "accelerator": "CPU" if s.accelerator == "NONE" else s.accelerator,
            "elapsed_ms": elapsed_ms,
            "ok": len(errors) == 0,
            "stdout": stdout,
            "stderr": stderr,
            "result": result_text,
            "errors": errors,
            "saved_images": saved_images,
            "truncated": truncated,
        }

    def manage_files(
        self,
        action: str,
        remote_path: str = "",
        local_path: Optional[str] = None,
        session_name: Optional[str] = None,
    ) -> dict[str, Any]:
        s = self._adopt_or_get_session(session_name)
        contents = ContentsClient(s)
        act = action.strip().lower()

        if act == "list":
            data = contents.list_dir(remote_path)
            entries = []
            if data.get("type") == "directory":
                for item in data.get("content", []):
                    entries.append(
                        {
                            "name": item.get("name"),
                            "path": item.get("path"),
                            "type": item.get("type"),
                            "size": item.get("size"),
                            "last_modified": item.get("last_modified"),
                        }
                    )
            else:
                entries.append(
                    {
                        "name": data.get("name"),
                        "path": data.get("path"),
                        "type": data.get("type"),
                        "size": data.get("size"),
                    }
                )
            return {"session_name": s.name, "action": "list", "remote_path": remote_path or "/", "entries": entries}

        if act == "upload":
            if not local_path:
                raise ValueError("local_path is required for upload.")
            lp = os.path.expanduser(local_path)
            if not os.path.isfile(lp):
                raise FileNotFoundError(f"Local file not found: {lp}")
            rpath = remote_path or os.path.basename(lp)
            contents.upload(lp, rpath)
            return {"session_name": s.name, "action": "upload", "local_path": lp, "remote_path": rpath}

        if act == "download":
            if not remote_path:
                raise ValueError("remote_path is required for download.")
            if not local_path:
                raise ValueError("local_path is required for download.")
            lp = os.path.expanduser(local_path)
            os.makedirs(os.path.dirname(os.path.abspath(lp)), exist_ok=True)
            contents.download(remote_path, lp)
            return {"session_name": s.name, "action": "download", "remote_path": remote_path, "local_path": lp}

        if act == "delete":
            if not remote_path:
                raise ValueError("remote_path is required for delete.")
            contents.rm(remote_path)
            return {"session_name": s.name, "action": "delete", "remote_path": remote_path}

        raise ValueError("action must be one of: list, upload, download, delete")


def _tool_result(text: str, structured: dict[str, Any], is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structured_content=structured,
        is_error=is_error,
    )


def _format_snapshot_text(snapshot: dict[str, Any]) -> str:
    auth = snapshot.get("auth") or {}
    if not auth.get("authenticated"):
        pending = auth.get("pending_login") or {}
        if pending.get("auth_url"):
            return (
                "Not signed in to Google Colab yet.\n"
                f"Open this link in your browser to sign in:\n{pending['auth_url']}\n"
                "Or click the login button in the Colab GPU panel."
            )
        return "Not signed in to Google Colab. Call colab_login or click Sign in in the Colab GPU panel."

    lines = [f"Signed in as: {auth.get('email') or 'Google Account'}"]
    usage = snapshot.get("usage")
    if usage:
        lines.append(
            f"Compute Units: {usage['balance_cu']:.2f} CU | "
            f"Burn rate: {usage['rate_cu_per_hr']:.2f} CU/hr | "
            f"Active assignments: {usage['assignments_count']}"
        )
    elif snapshot.get("usage_error"):
        lines.append(f"Compute Units: unavailable ({snapshot['usage_error']})")

    runtimes = snapshot.get("runtimes") or []
    if not runtimes:
        lines.append("Active runtimes: none")
    else:
        lines.append(f"Active runtimes ({len(runtimes)}):")
        for rt in runtimes:
            lines.append(
                f"  - [{rt['name']}] {rt['accelerator']} ({rt['shape']}, {rt['variant']}) | "
                f"status={rt['status']} | endpoint={rt['endpoint']}"
            )
    return "\n".join(lines)


def build_server(data_dir: Path, ui_html_path: Path, oauth_config_path: Optional[str] = None) -> MCPServer:
    auth = AuthManager(data_dir=data_dir, oauth_config_path=oauth_config_path)
    colab = ColabManager(data_dir=data_dir, auth=auth)

    mcp = MCPServer("colab-gpu")

    INLINE_UI = {"ui": {"resourceUri": APP_URI}}
    PANE_UI = {
        "ui": {"resourceUri": APP_URI},
        "com.google.antigravity/ui": {
            "entrypoints": [
                {"type": "aux_pane", "title": "Colab GPU"},
                {"type": "global", "title": "Colab GPU"},
            ]
        },
    }
    APP_ONLY = {"ui": {"visibility": ["app"]}}

    @mcp.resource(
        APP_URI,
        name="Colab GPU Dashboard",
        description="Interactive Google Colab GPU login, compute unit monitor, and runtime console.",
        mime_type="text/html;profile=mcp-app",
        meta={"ui": {"prefersBorder": False}},
    )
    def app_html() -> str:
        override = os.environ.get("COLAB_GPU_APP_HTML")
        target = Path(override) if override else ui_html_path
        if not target.exists():
            return (
                "<!doctype html><html><body style='font-family:system-ui;padding:16px'>"
                f"<h3>Colab GPU UI bundle missing</h3><p>Expected file at: {html_mod.escape(str(target))}</p>"
                "</body></html>"
            )
        return target.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Entrypoint & Model-Visible Tools
    # ------------------------------------------------------------------

    @mcp.tool(
        name="open_colab_gpu",
        title="Colab GPU",
        description=(
            "Open the interactive Google Colab GPU dashboard (browser OAuth login, "
            "Compute Units balance, active GPUs, quick start/stop, and Python console). "
            "Call this whenever the user wants to log in, inspect GPUs, or manage Colab runtimes."
        ),
        meta=PANE_UI,
    )
    async def open_colab_gpu(auto_start_login: bool = False) -> types.CallToolResult:
        try:
            snapshot = await asyncio.to_thread(colab.sync_and_snapshot)
            if not snapshot["auth"]["authenticated"] and auto_start_login:
                login_info = await asyncio.to_thread(auth.start_login, "loopback")
                snapshot["auth"]["pending_login"] = login_info
            return _tool_result(_format_snapshot_text(snapshot), {"view": "dashboard", **snapshot})
        except Exception as exc:
            return _tool_result(f"Error loading Colab GPU status: {exc}", {"error": str(exc)}, is_error=True)

    @mcp.tool(
        name="colab_login",
        title="Sign in to Google Colab",
        description=(
            "Generate a Google OAuth web login link so the user can sign in to their Google AI Ultra / "
            "Colab account in a browser. Defaults to one-click automatic localhost callback ('loopback'); "
            "supports 'remote' copy-paste fallback."
        ),
        meta=INLINE_UI,
    )
    async def colab_login(method: str = "loopback") -> types.CallToolResult:
        try:
            login_info = await asyncio.to_thread(auth.start_login, method)
            snapshot = await asyncio.to_thread(colab.sync_and_snapshot)
            snapshot["auth"]["pending_login"] = login_info
            text = (
                f"Google Colab OAuth login link ready ({login_info['method']} mode):\n"
                f"{login_info['auth_url']}\n\n"
                f"{login_info['instructions']}"
            )
            return _tool_result(text, {"view": "login", "login": login_info, **snapshot})
        except Exception as exc:
            return _tool_result(f"Failed to start login: {exc}", {"error": str(exc)}, is_error=True)

    @mcp.tool(
        name="colab_status",
        title="Colab GPU Status",
        description=(
            "Check Google Colab login status, remaining Compute Units (CCU), hourly burn rate, "
            "and all active CPU/GPU/TPU runtimes."
        ),
    )
    async def colab_status() -> types.CallToolResult:
        try:
            snapshot = await asyncio.to_thread(colab.sync_and_snapshot)
            return _tool_result(_format_snapshot_text(snapshot), snapshot)
        except Exception as exc:
            return _tool_result(f"Failed to fetch Colab status: {exc}", {"error": str(exc)}, is_error=True)

    @mcp.tool(
        name="colab_start_gpu",
        title="Start Colab GPU Runtime",
        description=(
            "Start or reuse a Google Colab cloud runtime. Supported accelerators: "
            "T4 (16GB), L4 (24GB), A100 (40/80GB), G4 (RTX PRO 6000 96GB Blackwell), "
            "H100 (80GB), V5E1 (TPU v5e), V6E1 (TPU v6e), CPU. "
            "Reuses an existing matching runtime by default to save Compute Units."
        ),
    )
    async def colab_start_gpu(
        accelerator: str = "T4",
        session_name: Optional[str] = None,
        high_mem: bool = False,
        reuse_existing: bool = True,
    ) -> types.CallToolResult:
        try:
            res = await asyncio.to_thread(
                colab.start_runtime,
                accelerator=accelerator,
                session_name=session_name,
                high_mem=high_mem,
                reuse_existing=reuse_existing,
            )
            rt = res["runtime"]
            action_word = "Reused" if res["reused"] else "Started"
            lines = [
                f"{action_word} Colab runtime [{rt['name']}]: {rt['accelerator']} ({rt['shape']}, {rt['variant']})",
                f"Endpoint: {rt['endpoint']}",
            ]
            if res.get("note"):
                lines.append(f"Note: {res['note']}")
            if res.get("usage"):
                u = res["usage"]
                lines.append(f"Balance: {u['balance_cu']:.2f} CU | Rate: {u['rate_cu_per_hr']:.2f} CU/hr")
            return _tool_result("\n".join(lines), res)
        except Exception as exc:
            return _tool_result(f"Failed to start Colab runtime: {exc}", {"error": str(exc)}, is_error=True)

    @mcp.tool(
        name="colab_stop_gpu",
        title="Stop Colab GPU Runtime",
        description=(
            "Stop and release one or all active Google Colab runtimes immediately so they stop "
            "consuming Compute Units. Always call this when finished with GPU tasks."
        ),
    )
    async def colab_stop_gpu(
        session_name: Optional[str] = None,
        endpoint: Optional[str] = None,
        stop_all: bool = False,
    ) -> types.CallToolResult:
        try:
            res = await asyncio.to_thread(
                colab.stop_runtime,
                session_name=session_name,
                endpoint=endpoint,
                stop_all=stop_all,
            )
            stopped = res.get("stopped") or []
            if not stopped:
                return _tool_result("No active runtimes to stop.", res)
            names = ", ".join(f"{r['name']} ({r['accelerator']})" for r in stopped)
            lines = [f"Stopped and released: {names}"]
            if res.get("usage"):
                u = res["usage"]
                lines.append(f"Balance: {u['balance_cu']:.2f} CU | Rate: {u['rate_cu_per_hr']:.2f} CU/hr")
            return _tool_result("\n".join(lines), res)
        except Exception as exc:
            return _tool_result(f"Failed to stop Colab runtime: {exc}", {"error": str(exc)}, is_error=True)

    @mcp.tool(
        name="colab_execute",
        title="Execute Code on Colab GPU",
        description=(
            "Execute Python code (or shell commands via !cmd / %%bash) inside a running Google Colab "
            "runtime's stateful Jupyter kernel (/content). Returns stdout, stderr, result value, "
            "tracebacks, and paths to any saved plot images."
        ),
    )
    async def colab_execute(
        code: str,
        session_name: Optional[str] = None,
        timeout: float = 120.0,
        env: Optional[dict[str, str]] = None,
    ) -> types.CallToolResult:
        try:
            res = await asyncio.to_thread(
                colab.execute_code,
                code=code,
                session_name=session_name,
                timeout=timeout,
                env=env,
            )
            parts = [f"[{res['session_name']} | {res['accelerator']} | {res['elapsed_ms']}ms]"]
            if res["stdout"]:
                parts.append(f"--- stdout ---\n{res['stdout'].rstrip()}")
            if res["result"]:
                parts.append(f"--- result ---\n{res['result'].rstrip()}")
            if res["stderr"]:
                parts.append(f"--- stderr ---\n{res['stderr'].rstrip()}")
            if res["errors"]:
                err_lines = []
                for e in res["errors"]:
                    tb = "".join(e.get("traceback") or [])
                    err_lines.append(tb or f"{e['ename']}: {e['evalue']}")
                parts.append("--- error ---\n" + "\n".join(err_lines))
            if res["saved_images"]:
                parts.append("Saved images:\n" + "\n".join(res["saved_images"]))
            return _tool_result("\n".join(parts), res, is_error=not res["ok"])
        except Exception as exc:
            return _tool_result(f"Execution failed: {exc}", {"error": str(exc)}, is_error=True)

    @mcp.tool(
        name="colab_files",
        title="Manage Colab Runtime Files",
        description=(
            "List, upload, download, or delete files inside a running Google Colab runtime "
            "(paths are relative to the container root '/', so Colab's /content directory is 'content/...', "
            "e.g. remote_path='content/train.py'). Actions: 'list', 'upload', 'download', 'delete'."
        ),
    )
    async def colab_files(
        action: str,
        remote_path: str = "",
        local_path: Optional[str] = None,
        session_name: Optional[str] = None,
    ) -> types.CallToolResult:
        try:
            res = await asyncio.to_thread(
                colab.manage_files,
                action=action,
                remote_path=remote_path,
                local_path=local_path,
                session_name=session_name,
            )
            if res["action"] == "list":
                entries = res["entries"]
                if not entries:
                    text = f"[{res['session_name']}] {res['remote_path']} is empty."
                else:
                    lines = [f"[{res['session_name']}] {res['remote_path']} ({len(entries)} items):"]
                    for e in entries:
                        kind = "DIR " if e["type"] == "directory" else "FILE"
                        size = f" ({e['size']} B)" if e.get("size") is not None else ""
                        lines.append(f"  {kind} {e['path']}{size}")
                    text = "\n".join(lines)
            elif res["action"] == "upload":
                text = f"Uploaded {res['local_path']} -> {res['session_name']}:{res['remote_path']}"
            elif res["action"] == "download":
                text = f"Downloaded {res['session_name']}:{res['remote_path']} -> {res['local_path']}"
            else:
                text = f"Deleted {res['session_name']}:{res['remote_path']}"
            return _tool_result(text, res)
        except Exception as exc:
            return _tool_result(f"File operation failed: {exc}", {"error": str(exc)}, is_error=True)

    # ------------------------------------------------------------------
    # App-Only Tools (Hidden from LLM; called exclusively by the MCP App UI)
    # ------------------------------------------------------------------

    @mcp.tool(name="app_refresh", title="Refresh Dashboard", meta=APP_ONLY)
    async def app_refresh() -> types.CallToolResult:
        try:
            snapshot = await asyncio.to_thread(colab.sync_and_snapshot)
            return _tool_result("ok", snapshot)
        except Exception as exc:
            return _tool_result(str(exc), {"error": str(exc)}, is_error=True)

    @mcp.tool(name="app_start_login", title="Start Browser OAuth Login", meta=APP_ONLY)
    async def app_start_login(method: str = "loopback") -> types.CallToolResult:
        try:
            login_info = await asyncio.to_thread(auth.start_login, method)
            return _tool_result("ok", {"login": login_info})
        except Exception as exc:
            return _tool_result(str(exc), {"error": str(exc)}, is_error=True)

    @mcp.tool(name="app_poll_login", title="Poll Browser OAuth Login", meta=APP_ONLY)
    async def app_poll_login() -> types.CallToolResult:
        try:
            summary = await asyncio.to_thread(auth.get_auth_summary)
            if summary["authenticated"]:
                snapshot = await asyncio.to_thread(colab.sync_and_snapshot)
                return _tool_result("authenticated", snapshot)
            return _tool_result("pending", {"auth": summary})
        except Exception as exc:
            return _tool_result(str(exc), {"error": str(exc)}, is_error=True)

    @mcp.tool(name="app_submit_remote_code", title="Submit Remote OAuth Code", meta=APP_ONLY)
    async def app_submit_remote_code(code: str) -> types.CallToolResult:
        try:
            await asyncio.to_thread(auth.complete_remote_login, code)
            snapshot = await asyncio.to_thread(colab.sync_and_snapshot)
            return _tool_result("authenticated", snapshot)
        except Exception as exc:
            return _tool_result(str(exc), {"error": str(exc)}, is_error=True)

    @mcp.tool(name="app_logout", title="Sign Out", meta=APP_ONLY)
    async def app_logout(clear_keyring: bool = False) -> types.CallToolResult:
        try:
            await asyncio.to_thread(auth.logout, clear_keyring)
            snapshot = await asyncio.to_thread(colab.sync_and_snapshot)
            return _tool_result("signed_out", snapshot)
        except Exception as exc:
            return _tool_result(str(exc), {"error": str(exc)}, is_error=True)

    @mcp.tool(name="app_restart_kernel", title="Restart Kernel", meta=APP_ONLY)
    async def app_restart_kernel(session_name: str) -> types.CallToolResult:
        try:
            res = await asyncio.to_thread(colab.restart_kernel, session_name)
            return _tool_result("restarted", res)
        except Exception as exc:
            return _tool_result(str(exc), {"error": str(exc)}, is_error=True)

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU MCP App Server")
    parser.add_argument(
        "--data_dir",
        default=os.environ.get("COLAB_GPU_DATA_DIR", os.path.expanduser("~/.config/colab-gpu-mcp")),
        help="Persistent directory for encrypted/private tokens, sessions, and plot outputs.",
    )
    parser.add_argument(
        "--ui_html",
        default=str(Path(__file__).resolve().parent.parent / "ui" / "dist" / "app.html"),
        help="Path to the bundled single-file MCP App HTML.",
    )
    parser.add_argument(
        "--oauth_config",
        default=os.environ.get("COLAB_GPU_OAUTH_CONFIG"),
        help="Optional custom Google OAuth Desktop client JSON path.",
    )
    args = parser.parse_args()

    server = build_server(
        data_dir=Path(os.path.expanduser(args.data_dir)),
        ui_html_path=Path(os.path.expanduser(args.ui_html)),
        oauth_config_path=args.oauth_config,
    )
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
