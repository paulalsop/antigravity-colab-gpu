"""Offline unit tests and live stdio MCP integration tests for colab-gpu v0.2.0."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

SERVER_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = SERVER_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import colab_gpu_server as srv
from colab_cli.client import Accelerator, ColabRequestError, Shape, Variant
from guardrails import GuardrailManager, recommended_idle_timeout_minutes
from redaction import redact_secrets
import remote_ops
from serving import (
    TunnelConfigStore,
    build_claude_proxy_source,
    build_client_snippets,
    build_vllm_launch_command,
    infer_parsers,
    recommend_vllm_defaults,
)


class TestRedaction(unittest.TestCase):
    def test_masks_common_secrets(self) -> None:
        sample = (
            "cf=cfat_1234567890abcdefghij12345 "
            "sk=sk-ant-api03-abcdefghijklmnopqrstuv "
            "colab=sk-colab-0123456789abcdef0123456789abcdef "
            "oauth=ya29.a0AfH6SMBx1234567890abcdef "
            "ref=1//0gABCDEF1234567890abcdefghijklmno "
            "gh=gho_1234567890abcdefghij123456 "
            "hf=hf_1234567890abcdefghij123456 "
            "hdr=Authorization: Bearer supersecretbearertoken123456 "
            "jwt=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdef1234567890 "
            "env=TUNNEL_TOKEN=myverylongsecretvalue12345"
        )
        redacted = redact_secrets(sample)
        for leak in (
            "1234567890abcdefghij",
            "0123456789abcdef",
            "a0AfH6SMBx",
            "supersecretbearertoken",
            "myverylongsecretvalue",
            "eyJhbGciOiJIUzI1Ni",
        ):
            self.assertNotIn(leak, redacted)
        self.assertIn("cfat_[REDACTED]", redacted)
        self.assertIn("sk-[REDACTED]", redacted)
        self.assertIn("ya29.[REDACTED]", redacted)
        self.assertIn("gh_[REDACTED]", redacted)
        self.assertIn("hf_[REDACTED]", redacted)
        self.assertIn("Bearer [REDACTED]", redacted)
        self.assertIn("eyJ[REDACTED_TOKEN]", redacted)

    def test_preserves_normal_logs(self) -> None:
        normal = "NVIDIA A100-SXM4-80GB, 76944 MiB / 81920 MiB | throughput 103.5 tok/s"
        self.assertEqual(redact_secrets(normal), normal)


class TestGuardrails(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name)
        self.gm = GuardrailManager(self.data_dir)

    def tearDown(self) -> None:
        self.gm.stop_watchdog()
        self.tmp.cleanup()

    def test_config_persistence_and_permissions(self) -> None:
        self.gm.update_config(min_balance_cu=300.0, idle_timeout_minutes=0, auto_idle_by_tier=False, check_interval_seconds=45)
        mode = stat.S_IMODE(os.stat(self.gm.config_path).st_mode)
        self.assertEqual(mode, 0o600)

        reloaded = GuardrailManager(self.data_dir)
        cfg = reloaded.get_config()
        self.assertEqual(cfg.min_balance_cu, 300.0)
        self.assertEqual(cfg.idle_timeout_minutes, 0)
        self.assertFalse(cfg.auto_idle_by_tier)
        self.assertEqual(cfg.check_interval_seconds, 45)

    def test_min_balance_floor_triggers_only_at_or_below_threshold(self) -> None:
        self.gm.update_config(min_balance_cu=300.0)
        stops: list[dict] = []

        def fake_stop(**kwargs):
            stops.append(kwargs)
            return {"stopped": []}

        def make_snap(bal: float):
            return {
                "auth": {"authenticated": True},
                "usage": {"balance_cu": bal, "rate_cu_per_hr": 13.1, "assignments_count": 1},
                "runtimes": [{"name": "a100-1", "endpoint": "ep-1", "accelerator": "A100"}],
            }

        # Above 300 CU: should NOT stop
        res_above = self.gm.evaluate_once(snapshot_fn=lambda: make_snap(300.5), stop_fn=fake_stop)
        self.assertIsNone(res_above)
        self.assertEqual(len(stops), 0)

        # At 300.0 CU: MUST stop all
        res_hit = self.gm.evaluate_once(snapshot_fn=lambda: make_snap(300.0), stop_fn=fake_stop)
        self.assertIsNotNone(res_hit)
        self.assertEqual(res_hit["rule"], "min_balance_cu")
        self.assertEqual(len(stops), 1)
        self.assertTrue(stops[0]["stop_all"])

    def test_max_spend_cap_triggers_and_resets_baseline(self) -> None:
        self.gm.update_config(max_spend_cu=20.0, current_balance_cu=1000.0)
        stops: list[dict] = []
        snap = {
            "auth": {"authenticated": True},
            "usage": {"balance_cu": 979.5, "rate_cu_per_hr": 13.1, "assignments_count": 1},
            "runtimes": [{"name": "a100-1", "endpoint": "ep-1", "accelerator": "A100"}],
        }
        trig = self.gm.evaluate_once(snapshot_fn=lambda: snap, stop_fn=lambda **kw: stops.append(kw) or {})
        self.assertIsNotNone(trig)
        self.assertEqual(trig["rule"], "max_spend_cu")
        self.assertEqual(len(stops), 1)
        self.assertIsNone(self.gm.get_config().spend_baseline_cu)

    def test_idle_timeout_respects_remote_serving_activity_and_extend(self) -> None:
        self.gm.update_config(auto_idle_by_tier=True)
        self.assertEqual(recommended_idle_timeout_minutes("T4"), 60)
        self.assertEqual(recommended_idle_timeout_minutes("A100"), 30)

        snap = {
            "auth": {"authenticated": True},
            "usage": {"balance_cu": 500.0, "rate_cu_per_hr": 13.1, "assignments_count": 1},
            "runtimes": [{"name": "a100-1", "endpoint": "ep-1", "accelerator": "A100"}],
        }
        self.gm.sync_active_runtimes(snap["runtimes"], current_balance_cu=500.0)
        # Age runtime beyond 30m
        self.gm._tracks["ep-1"].last_activity_at = time.time() - 35 * 60

        stops: list[dict] = []
        # Remote serving proxy saw a request 10 seconds ago -> MUST renew and NOT stop!
        trig = self.gm.evaluate_once(
            snapshot_fn=lambda: snap,
            stop_fn=lambda **kw: stops.append(kw) or {},
            activity_probe_fn=lambda _name: time.time() - 10,
        )
        self.assertIsNone(trig)
        self.assertEqual(len(stops), 0)

        # Age again and probe returns None -> MUST stop that specific endpoint
        self.gm._tracks["ep-1"].last_activity_at = time.time() - 35 * 60
        trig2 = self.gm.evaluate_once(
            snapshot_fn=lambda: snap,
            stop_fn=lambda **kw: stops.append(kw) or {},
            activity_probe_fn=lambda _name: None,
        )
        self.assertIsNotNone(trig2)
        self.assertEqual(trig2["rule"], "idle_timeout")
        self.assertEqual(stops[0]["endpoint"], "ep-1")

    def test_billing_history_recorded(self) -> None:
        rt = {"name": "a100-1", "endpoint": "ep-1", "accelerator": "A100"}
        self.gm.touch_runtime("ep-1", "a100-1", "A100", current_balance_cu=2500.0)
        bill = self.gm.record_stop_bill(rt, end_balance_cu=2486.5, reason="manual_stop")
        self.assertEqual(bill["spent_cu"], 13.5)
        hist = self.gm.get_billing_history(limit=5)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["spent_cu"], 13.5)


class TestServingAndTunnel(unittest.TestCase):
    def test_tunnel_store_hides_raw_token_in_public_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = TunnelConfigStore(Path(td))
            self.assertEqual(store.get_public_summary(), {"configured": False, "hostname": None})
            saved = store.save("https://llm.example.com/", "eyJhSuperSecretTokenValue1234567890")
            self.assertEqual(saved, {"configured": True, "hostname": "llm.example.com"})
            self.assertNotIn("tunnel_token", saved)
            mode = stat.S_IMODE(os.stat(store.path).st_mode)
            self.assertEqual(mode, 0o600)
            self.assertEqual(store.load_raw()["hostname"], "llm.example.com")
            self.assertEqual(store.clear(), {"configured": False, "hostname": None})

    def test_generated_claude_proxy_compiles_cleanly(self) -> None:
        src = build_claude_proxy_source("claude-opus-4-6", "GLM-4.7-Flash", 202752)
        compile(src, "/content/claude_proxy.py", "exec")
        self.assertIn("x-api-key", src)
        self.assertIn("/__colab_stats", src)
        self.assertIn("claude-opus-4-6", src)
        self.assertIn("max_tokens", src)

    def test_helpers(self) -> None:
        self.assertEqual(infer_parsers("/content/GLM-4.7-Flash"), ("glm47", "glm45"))
        self.assertEqual(infer_parsers("Qwen/Qwen3-30B-A3B"), ("hermes", "qwen3"))
        self.assertEqual(recommend_vllm_defaults("T4")["dtype"], "float16")
        self.assertEqual(recommend_vllm_defaults("A100", 80.0)["max_model_len"], 131072)
        cmd = build_vllm_launch_command(
            model_id="/content/GLM-4.7-Flash",
            real_model_name="GLM-4.7-Flash",
            dtype="bfloat16",
            max_model_len=131072,
            gpu_memory_utilization=0.92,
            tool_call_parser="glm47",
            reasoning_parser="glm45",
        )
        self.assertIn("/content/vllm-venv/bin/vllm serve", cmd)
        snippets = build_client_snippets("https://llm.example.com", "claude-opus-4-6", "sk-colab-test")
        self.assertIn("ANTHROPIC_BASE_URL=https://llm.example.com", snippets["claude_code_cmd"])


class TestRemoteOpsLocalSandbox(unittest.TestCase):
    def test_bg_job_lifecycle_real_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            old_root = remote_ops.JOB_ROOT
            remote_ops.JOB_ROOT = td
            try:
                # 1. Start a detached job that prints and sleeps
                start_code = remote_ops.build_bg_start_script(
                    job_id="demo-1",
                    name="demo-sleeper",
                    command="echo 'hello-bg-job'; sleep 30",
                    workdir=td,
                )
                p1 = subprocess.run([sys.executable, "-c", start_code], capture_output=True, text=True, check=True)
                meta = remote_ops.parse_marked_json(p1.stdout)
                self.assertEqual(meta["job_id"], "demo-1")
                self.assertGreater(meta["pid"], 1)

                time.sleep(0.3)

                # 2. Check status + log tail
                status_code = remote_ops.build_bg_status_script(job_id="demo-1", tail=20)
                p2 = subprocess.run([sys.executable, "-c", status_code], capture_output=True, text=True, check=True)
                st = remote_ops.parse_marked_json(p2.stdout)
                self.assertTrue(st["found"])
                self.assertTrue(st["job"]["alive"])
                self.assertIn("hello-bg-job", st["job"]["log_tail"])

                # 3. Stop job cleanly
                stop_code = remote_ops.build_bg_stop_script(job_id="demo-1")
                p3 = subprocess.run([sys.executable, "-c", stop_code], capture_output=True, text=True, check=True)
                stopped = remote_ops.parse_marked_json(p3.stdout)
                self.assertTrue(stopped["found"])
                self.assertTrue(stopped["stopped"])

                # 4. Verify job is no longer running
                p4 = subprocess.run([sys.executable, "-c", status_code], capture_output=True, text=True, check=True)
                st2 = remote_ops.parse_marked_json(p4.stdout)
                self.assertFalse(st2["job"]["alive"])
            finally:
                remote_ops.JOB_ROOT = old_root


class TestColabManagerResilience(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name)
        self.auth = MagicMock()
        self.auth.get_auth_summary.return_value = {"authenticated": True, "email": "test@example.com", "name": "Test"}
        self.auth.get_valid_credentials.return_value = MagicMock()
        self.mgr = srv.ColabManager(data_dir=self.data_dir, auth=self.auth)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _fake_assignment(self, endpoint: str, acc: Accelerator, token: str = "tok-1") -> Any:
        proxy = SimpleNamespace(
            token=token,
            url="https://proxy.example.com",
            expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1),
        )
        return SimpleNamespace(
            endpoint=endpoint,
            accelerator=acc,
            variant=Variant.GPU,
            machine_shape=Shape.HIGH_RAM,
            runtime_proxy_info=proxy,
        )

    def test_start_runtime_503_fallback_chain_succeeds_on_second(self) -> None:
        fake_client = MagicMock()
        fake_client.get_consumption_user_info.return_value = SimpleNamespace(
            paid_compute_units_balance=2000.0,
            consumption_rate_hourly=0.0,
            assignments_count=0,
        )
        fake_client.list_assignments.return_value = []

        err_503 = ColabRequestError("503 Service Unavailable", request=SimpleNamespace(), response=SimpleNamespace(status_code=503))

        assigned_a100 = self._fake_assignment("gpu-a100-ep1234", Accelerator.A100)

        def assign_side_effect(_nb_id, variant, accelerator, shape):
            if accelerator == Accelerator.G4:
                raise err_503
            fake_client.list_assignments.return_value = [assigned_a100]
            return assigned_a100

        fake_client.assign.side_effect = assign_side_effect

        with patch.object(self.mgr, "_get_client", return_value=fake_client):
            res = self.mgr.start_runtime(
                accelerator="G4",
                fallback_accelerators=["A100", "L4"],
                reuse_existing=False,
            )
        self.assertFalse(res["reused"])
        self.assertEqual(res["runtime"]["accelerator"], "A100")
        self.assertEqual(len(res["fallback_attempts"]), 1)
        self.assertEqual(res["fallback_attempts"][0]["accelerator"], "G4")

    def test_start_runtime_all_503_sets_can_web_adopt(self) -> None:
        fake_client = MagicMock()
        fake_client.list_assignments.return_value = []
        err_503 = ColabRequestError("503 Service Unavailable", request=SimpleNamespace(), response=SimpleNamespace(status_code=503))
        fake_client.assign.side_effect = err_503

        with patch.object(self.mgr, "_get_client", return_value=fake_client):
            with self.assertRaises(srv.AllocationFailedError) as ctx:
                self.mgr.start_runtime(accelerator="G4", fallback_accelerators=["A100"], reuse_existing=False)
        self.assertTrue(ctx.exception.can_web_adopt)
        self.assertEqual(len(ctx.exception.attempts), 2)

    def test_execute_auto_heals_connection_drop_and_redacts_secrets(self) -> None:
        fake_client = MagicMock()
        fake_client.list_assignments.side_effect = [
            [self._fake_assignment("gpu-a100-ep1234", Accelerator.A100, token="tok-old")],
            [self._fake_assignment("gpu-a100-ep1234", Accelerator.A100, token="tok-new")],
        ]

        call_count = {"n": 0}

        class FakeRuntime:
            def __init__(self, url, token, **kwargs):
                self.token = token

            def execute_code(self, code, timeout=30.0):
                call_count["n"] += 1
                if self.token == "tok-old":
                    raise ConnectionError("Connection was lost")
                if "chdir('/content')" in code:
                    return []
                return [{"output_type": "stream", "name": "stdout", "text": "leaked=cfat_1234567890abcdefghijklmnop\n"}]

            def stop(self, shutdown_kernel=False):
                pass

        with (
            patch.object(self.mgr, "_get_client", return_value=fake_client),
            patch.object(srv, "ColabRuntime", FakeRuntime),
        ):
            res = self.mgr.execute_code("print('hi')", redact=True)

        self.assertTrue(res["ok"])
        self.assertTrue(res["reconnected"])
        self.assertIn("cfat_[REDACTED]", res["stdout"])
        self.assertNotIn("1234567890abcdefghij", res["stdout"])


class TestStdioMcpServerIntegration(unittest.TestCase):
    def test_stdio_handshake_tools_resource_and_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ui_html = REPO_DIR / "ui" / "dist" / "app.html"
            env = {**os.environ, "COLAB_GPU_DISABLE_KEYRING": "1"}
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(SERVER_DIR / "colab_gpu_server.py"),
                    f"--data_dir={td}",
                    f"--ui_html={ui_html}",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert proc.stdin and proc.stdout

            def send(obj: dict) -> None:
                proc.stdin.write(json.dumps(obj) + "\n")
                proc.stdin.flush()

            def recv() -> dict:
                line = proc.stdout.readline()
                if not line:
                    err = proc.stderr.read() if proc.stderr else ""
                    self.fail(f"Server closed stdout unexpectedly. stderr={err}")
                return json.loads(line)

            try:
                # 1. Initialize
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "test-client", "version": "1.0"},
                        },
                    }
                )
                init_resp = recv()
                self.assertIn("result", init_resp)
                send({"jsonrpc": "2.0", "method": "notifications/initialized"})

                # 2. List tools & verify v0.2.0 toolset
                send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                tools_resp = recv()
                tools_by_name = {t["name"]: t for t in tools_resp["result"]["tools"]}
                expected_model_tools = {
                    "open_colab_gpu",
                    "colab_login",
                    "colab_status",
                    "colab_start_gpu",
                    "colab_stop_gpu",
                    "colab_restart_kernel",
                    "colab_execute",
                    "colab_files",
                    "colab_bg_start",
                    "colab_bg_status",
                    "colab_bg_stop",
                    "colab_guardrails",
                    "colab_telemetry",
                    "colab_tunnel_config",
                    "colab_serve_llm",
                }
                self.assertTrue(expected_model_tools.issubset(tools_by_name.keys()))
                self.assertIn("app_save_tunnel_config", tools_by_name)
                self.assertEqual(tools_by_name["app_save_tunnel_config"]["_meta"]["ui"]["visibility"], ["app"])

                # 3. Read MCP App UI resource
                send({"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "ui://colab-gpu/app.html"}})
                res_resp = recv()
                html_text = res_resp["result"]["contents"][0]["text"]
                self.assertIn("<!doctype html>", html_text.lower())
                self.assertGreater(len(html_text), 20_000)

                # 4. Configure guardrails via MCP tool
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "colab_guardrails",
                            "arguments": {"action": "configure", "min_balance_cu": 300, "idle_timeout_minutes": 0},
                        },
                    }
                )
                g_resp = recv()
                self.assertFalse(g_resp["result"].get("isError", False))
                self.assertEqual(g_resp["result"]["structuredContent"]["guardrails"]["config"]["min_balance_cu"], 300.0)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe:
                        pipe.close()


if __name__ == "__main__":
    unittest.main()
