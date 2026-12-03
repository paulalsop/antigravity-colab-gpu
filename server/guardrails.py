"""Compute Unit guardrails, idle auto-shutdown watchdog, and session billing history."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from colab_cli.state import make_private, private_opener

logger = logging.getLogger("colab-gpu-mcp.guardrails")

# Default per-tier idle timeouts (minutes) used when auto_idle_by_tier=True.
TIER_IDLE_DEFAULTS_MINUTES: dict[str, int] = {
    "T4": 60,
    "L4": 60,
    "CPU": 60,
    "V5E1": 60,
    "A100": 30,
    "G4": 30,
    "H100": 30,
    "V6E1": 30,
}


def recommended_idle_timeout_minutes(accelerator: str) -> int:
    """Return tier-based default idle shutdown timeout in minutes."""
    return TIER_IDLE_DEFAULTS_MINUTES.get((accelerator or "").upper(), 30)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class GuardrailConfig:
    """Persistent user safety guardrails to prevent runaway Compute Unit burn."""

    # Automatically stop all active runtimes when remaining CU drops to or below this floor.
    # None or <= 0 disables the floor check.
    min_balance_cu: Optional[float] = None

    # Automatically stop a runtime after N minutes with no MCP/serving activity.
    # 0 disables fixed idle auto-shutdown.
    idle_timeout_minutes: int = 0

    # When True (and idle_timeout_minutes == 0), apply per-tier defaults:
    # T4/L4/CPU/V5E1 = 60 min, A100/G4/H100/V6E1 = 30 min.
    auto_idle_by_tier: bool = False

    # Automatically stop all active runtimes once CU spent since baseline >= max_spend_cu.
    max_spend_cu: Optional[float] = None
    spend_baseline_cu: Optional[float] = None

    # Watchdog polling interval in seconds.
    check_interval_seconds: int = 60

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def effective_idle_minutes(self, accelerator: str) -> int:
        if self.idle_timeout_minutes > 0:
            return self.idle_timeout_minutes
        if self.auto_idle_by_tier:
            return recommended_idle_timeout_minutes(accelerator)
        return 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GuardrailConfig":
        min_bal = data.get("min_balance_cu")
        max_spend = data.get("max_spend_cu")
        baseline = data.get("spend_baseline_cu")
        return cls(
            min_balance_cu=round(float(min_bal), 2) if (min_bal is not None and float(min_bal) > 0) else None,
            idle_timeout_minutes=max(0, int(data.get("idle_timeout_minutes") or 0)),
            auto_idle_by_tier=bool(data.get("auto_idle_by_tier", False)),
            max_spend_cu=round(float(max_spend), 2) if (max_spend is not None and float(max_spend) > 0) else None,
            spend_baseline_cu=round(float(baseline), 2) if baseline is not None else None,
            check_interval_seconds=max(15, int(data.get("check_interval_seconds") or 60)),
        )


@dataclass
class RuntimeTrack:
    endpoint: str
    name: str
    accelerator: str
    started_at: float = field(default_factory=time.time)
    last_activity_at: float = field(default_factory=time.time)
    start_balance_cu: Optional[float] = None


class GuardrailManager:
    """Persists guardrail rules, tracks runtime activity & bills, and runs a background watchdog."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "guardrails.json"
        self.billing_path = self.data_dir / "billing_history.json"
        self._lock = threading.RLock()
        self._config = self._load_config()
        self._tracks: dict[str, RuntimeTrack] = {}  # keyed by endpoint
        self._last_check_at: Optional[float] = None
        self._last_balance_cu: Optional[float] = None
        self._last_trigger: Optional[dict[str, Any]] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _load_config(self) -> GuardrailConfig:
        if self.config_path.exists():
            try:
                return GuardrailConfig.from_dict(json.loads(self.config_path.read_text(encoding="utf-8")))
            except Exception as exc:
                logger.warning("Failed to read guardrails.json: %s", exc)
        return GuardrailConfig()

    def _save_config(self) -> None:
        raw = json.dumps(self._config.to_dict(), indent=2)
        with open(self.config_path, "w", encoding="utf-8", opener=private_opener) as f:
            f.write(raw)
        make_private(str(self.config_path))

    def get_config(self) -> GuardrailConfig:
        with self._lock:
            return GuardrailConfig.from_dict(self._config.to_dict())

    def update_config(
        self,
        *,
        min_balance_cu: Any = ...,
        idle_timeout_minutes: Any = ...,
        auto_idle_by_tier: Any = ...,
        max_spend_cu: Any = ...,
        current_balance_cu: Optional[float] = None,
        check_interval_seconds: Any = ...,
    ) -> GuardrailConfig:
        with self._lock:
            idle_changed = False
            if min_balance_cu is not ...:
                if min_balance_cu is None or float(min_balance_cu) <= 0:
                    self._config.min_balance_cu = None
                else:
                    self._config.min_balance_cu = round(float(min_balance_cu), 2)
            if idle_timeout_minutes is not ...:
                val = 0 if idle_timeout_minutes is None else max(0, int(idle_timeout_minutes))
                self._config.idle_timeout_minutes = val
                idle_changed = True
            if auto_idle_by_tier is not ... and auto_idle_by_tier is not None:
                self._config.auto_idle_by_tier = bool(auto_idle_by_tier)
                idle_changed = True
            if idle_changed:
                # Reset activity clock when enabling/changing idle timeout so active GPUs aren't killed immediately.
                now = time.time()
                for tr in self._tracks.values():
                    tr.last_activity_at = now
            if max_spend_cu is not ...:
                if max_spend_cu is None or float(max_spend_cu) <= 0:
                    self._config.max_spend_cu = None
                    self._config.spend_baseline_cu = None
                else:
                    self._config.max_spend_cu = round(float(max_spend_cu), 2)
                    if current_balance_cu is not None:
                        self._config.spend_baseline_cu = round(float(current_balance_cu), 2)
            if check_interval_seconds is not ... and check_interval_seconds is not None:
                self._config.check_interval_seconds = max(15, int(check_interval_seconds))
            self._save_config()
            return self.get_config()

    def disable_all(self) -> GuardrailConfig:
        return self.update_config(
            min_balance_cu=None,
            idle_timeout_minutes=0,
            auto_idle_by_tier=False,
            max_spend_cu=None,
        )

    def touch_runtime(
        self,
        endpoint: str,
        name: str,
        accelerator: str,
        current_balance_cu: Optional[float] = None,
        activity_ts: Optional[float] = None,
    ) -> None:
        now = activity_ts if activity_ts is not None else time.time()
        with self._lock:
            tr = self._tracks.get(endpoint)
            if tr is None:
                self._tracks[endpoint] = RuntimeTrack(
                    endpoint=endpoint,
                    name=name,
                    accelerator=accelerator,
                    started_at=time.time(),
                    last_activity_at=now,
                    start_balance_cu=current_balance_cu,
                )
            else:
                tr.name = name
                tr.accelerator = accelerator
                tr.last_activity_at = max(tr.last_activity_at, now)
            if (
                self._config.max_spend_cu is not None
                and self._config.spend_baseline_cu is None
                and current_balance_cu is not None
            ):
                self._config.spend_baseline_cu = round(float(current_balance_cu), 2)
                self._save_config()

    def extend_idle(self, extra_minutes: int = 30, endpoint: Optional[str] = None) -> dict[str, Any]:
        """Push last_activity_at forward by extra_minutes (effectively adding extra grace time)."""
        now = time.time()
        minutes = max(1, int(extra_minutes))
        with self._lock:
            targets = (
                [self._tracks[endpoint]] if (endpoint and endpoint in self._tracks) else list(self._tracks.values())
            )
            for tr in targets:
                base = max(tr.last_activity_at, now)
                tr.last_activity_at = base + minutes * 60
            return {"extended_count": len(targets), "extra_minutes": minutes}

    def sync_active_runtimes(
        self,
        runtimes: list[dict[str, Any]],
        current_balance_cu: Optional[float] = None,
    ) -> None:
        now = time.time()
        active_eps = {r["endpoint"] for r in runtimes}
        with self._lock:
            if current_balance_cu is not None:
                self._last_balance_cu = round(float(current_balance_cu), 2)
            for r in runtimes:
                ep = r["endpoint"]
                if ep not in self._tracks:
                    self._tracks[ep] = RuntimeTrack(
                        endpoint=ep,
                        name=r["name"],
                        accelerator=r["accelerator"],
                        started_at=now,
                        last_activity_at=now,
                        start_balance_cu=current_balance_cu,
                    )
                else:
                    self._tracks[ep].name = r["name"]
                    self._tracks[ep].accelerator = r["accelerator"]
                    if self._tracks[ep].start_balance_cu is None and current_balance_cu is not None:
                        self._tracks[ep].start_balance_cu = current_balance_cu
            if (
                runtimes
                and self._config.max_spend_cu is not None
                and self._config.spend_baseline_cu is None
                and current_balance_cu is not None
            ):
                self._config.spend_baseline_cu = round(float(current_balance_cu), 2)
                self._save_config()
            # Prune vanished endpoints
            for ep in list(self._tracks.keys()):
                if ep not in active_eps:
                    del self._tracks[ep]

    def record_stop_bill(
        self,
        runtime: dict[str, Any],
        *,
        end_balance_cu: Optional[float],
        reason: str,
        fallback_start_balance_cu: Optional[float] = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            tr = self._tracks.pop(runtime["endpoint"], None)
            duration_min = round((now - tr.started_at) / 60.0, 1) if tr else None
            start_bal = tr.start_balance_cu if (tr and tr.start_balance_cu is not None) else fallback_start_balance_cu
            spent_cu = None
            if start_bal is not None and end_balance_cu is not None:
                spent_cu = round(max(0.0, start_bal - end_balance_cu), 2)
            entry = {
                "timestamp": _utc_now_iso(),
                "name": runtime.get("name"),
                "endpoint": runtime.get("endpoint"),
                "accelerator": runtime.get("accelerator"),
                "duration_minutes": duration_min,
                "start_balance_cu": start_bal,
                "end_balance_cu": end_balance_cu,
                "spent_cu": spent_cu,
                "reason": reason,
            }
            history = self.get_billing_history(limit=50)
            history.insert(0, entry)
            history = history[:50]
            with open(self.billing_path, "w", encoding="utf-8", opener=private_opener) as f:
                json.dump(history, f, indent=2)
            make_private(str(self.billing_path))
            return entry

    def get_billing_history(self, limit: int = 10) -> list[dict[str, Any]]:
        if not self.billing_path.exists():
            return []
        try:
            data = json.loads(self.billing_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data[:limit]
        except Exception:
            pass
        return []

    def get_status_snapshot(self, current_balance_cu: Optional[float] = None) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            bal = current_balance_cu if current_balance_cu is not None else self._last_balance_cu
            cfg = self._config
            spent_since_baseline = None
            remaining_until_floor = None
            if bal is not None and cfg.min_balance_cu is not None:
                remaining_until_floor = round(bal - cfg.min_balance_cu, 2)
            if bal is not None and cfg.spend_baseline_cu is not None:
                spent_since_baseline = round(max(0.0, cfg.spend_baseline_cu - bal), 2)

            idle_countdowns: dict[str, int] = {}
            idle_limits: dict[str, int] = {}
            for ep, tr in self._tracks.items():
                eff_min = cfg.effective_idle_minutes(tr.accelerator)
                if eff_min > 0:
                    limit_sec = eff_min * 60
                    left = int(limit_sec - (now - tr.last_activity_at))
                    idle_countdowns[ep] = max(0, left)
                    idle_limits[ep] = eff_min

            return {
                "config": cfg.to_dict(),
                "watchdog_running": bool(self._thread and self._thread.is_alive()),
                "last_check_at": (
                    datetime.fromtimestamp(self._last_check_at, tz=timezone.utc).isoformat()
                    if self._last_check_at
                    else None
                ),
                "remaining_until_floor_cu": remaining_until_floor,
                "spent_since_baseline_cu": spent_since_baseline,
                "idle_seconds_left_by_endpoint": idle_countdowns,
                "idle_limit_minutes_by_endpoint": idle_limits,
                "last_trigger": self._last_trigger,
                "recent_bills": self.get_billing_history(limit=10),
            }

    def evaluate_once(
        self,
        *,
        snapshot_fn: Callable[[], dict[str, Any]],
        stop_fn: Callable[..., dict[str, Any]],
        activity_probe_fn: Optional[Callable[[str], Optional[float]]] = None,
    ) -> Optional[dict[str, Any]]:
        """Evaluate all active guardrails once. Returns trigger info if any runtime was auto-stopped."""
        with self._lock:
            cfg = self.get_config()
            has_any_rule = (
                cfg.min_balance_cu is not None
                or cfg.idle_timeout_minutes > 0
                or cfg.auto_idle_by_tier
                or cfg.max_spend_cu is not None
            )
        if not has_any_rule:
            return None

        try:
            snap = snapshot_fn()
        except Exception as exc:
            logger.debug("Guardrail watchdog snapshot skipped: %s", exc)
            return None

        self._last_check_at = time.time()
        auth = snap.get("auth") or {}
        if not auth.get("authenticated"):
            return None

        runtimes = snap.get("runtimes") or []
        usage = snap.get("usage") or {}
        balance = usage.get("balance_cu")
        self.sync_active_runtimes(runtimes, current_balance_cu=balance)

        if not runtimes:
            return None

        # Rule 1: Minimum Compute Unit balance floor (highest priority!)
        if cfg.min_balance_cu is not None and balance is not None and balance <= cfg.min_balance_cu:
            reason = f"min_balance_cu_reached ({balance:.2f} <= {cfg.min_balance_cu:.2f} CU)"
            logger.warning("Guardrail triggered: %s — stopping all %d active runtime(s).", reason, len(runtimes))
            stop_fn(stop_all=True, reason=reason)
            trig = {
                "timestamp": _utc_now_iso(),
                "rule": "min_balance_cu",
                "reason": reason,
                "stopped_count": len(runtimes),
            }
            with self._lock:
                self._last_trigger = trig
            return trig

        # Rule 2: Session spend cap
        if (
            cfg.max_spend_cu is not None
            and cfg.spend_baseline_cu is not None
            and balance is not None
            and (cfg.spend_baseline_cu - balance) >= cfg.max_spend_cu
        ):
            spent = cfg.spend_baseline_cu - balance
            reason = f"max_spend_cu_reached (spent {spent:.2f} >= {cfg.max_spend_cu:.2f} CU)"
            logger.warning("Guardrail triggered: %s — stopping all active runtime(s).", reason)
            stop_fn(stop_all=True, reason=reason)
            trig = {
                "timestamp": _utc_now_iso(),
                "rule": "max_spend_cu",
                "reason": reason,
                "stopped_count": len(runtimes),
            }
            with self._lock:
                self._last_trigger = trig
                # Reset baseline so a future manual session starts a fresh spend window.
                self._config.spend_baseline_cu = None
                self._save_config()
            return trig

        # Rule 3: Per-runtime idle timeout (fixed or per-tier)
        now = time.time()
        candidates: list[tuple[str, str, int]] = []
        with self._lock:
            for ep, tr in self._tracks.items():
                eff_min = cfg.effective_idle_minutes(tr.accelerator)
                if eff_min > 0 and (now - tr.last_activity_at) >= eff_min * 60:
                    candidates.append((ep, tr.name, eff_min))

        if candidates:
            stopped = 0
            for ep, rname, eff_min in candidates:
                # Before killing for idleness, probe remote serving activity (e.g. Claude proxy requests).
                if activity_probe_fn is not None:
                    try:
                        remote_ts = activity_probe_fn(rname)
                        if remote_ts is not None and (now - remote_ts) < eff_min * 60:
                            with self._lock:
                                if ep in self._tracks:
                                    self._tracks[ep].last_activity_at = max(self._tracks[ep].last_activity_at, remote_ts)
                            logger.info("Renewed idle clock for %s based on live remote serving activity.", rname)
                            continue
                    except Exception as exc:
                        logger.debug("Remote activity probe skipped for %s: %s", rname, exc)

                reason = f"idle_timeout_{eff_min}m"
                logger.warning("Idle guardrail triggered for %s (%s).", ep, reason)
                try:
                    stop_fn(endpoint=ep, reason=reason)
                    stopped += 1
                except Exception as exc:
                    logger.warning("Failed auto-stopping idle endpoint %s: %s", ep, exc)
            if stopped:
                trig = {
                    "timestamp": _utc_now_iso(),
                    "rule": "idle_timeout",
                    "reason": f"Auto-stopped {stopped} idle runtime(s) after inactivity timeout.",
                    "stopped_count": stopped,
                }
                with self._lock:
                    self._last_trigger = trig
                return trig

        return None

    def start_watchdog(
        self,
        *,
        snapshot_fn: Callable[[], dict[str, Any]],
        stop_fn: Callable[..., dict[str, Any]],
        activity_probe_fn: Optional[Callable[[str], Optional[float]]] = None,
    ) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop_event.clear()

            def loop() -> None:
                # Slight startup grace period so initial MCP handshake completes smoothly.
                self._stop_event.wait(10.0)
                while not self._stop_event.is_set():
                    try:
                        self.evaluate_once(
                            snapshot_fn=snapshot_fn,
                            stop_fn=stop_fn,
                            activity_probe_fn=activity_probe_fn,
                        )
                    except Exception as exc:
                        logger.debug("Watchdog cycle error: %s", exc)
                    interval = self.get_config().check_interval_seconds
                    self._stop_event.wait(float(interval))

            self._thread = threading.Thread(target=loop, name="colab-gpu-guardrail-watchdog", daemon=True)
            self._thread.start()

    def stop_watchdog(self) -> None:
        self._stop_event.set()
