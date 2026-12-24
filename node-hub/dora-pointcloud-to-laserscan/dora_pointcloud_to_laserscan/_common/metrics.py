"""Per-frame latency (P50/P95) and validity metrics tracker for SOW acceptance reports."""

from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dora_pointcloud_to_laserscan._common.header import VALIDITY_ERROR_CODES


def _get_peak_rss_mb() -> float:
    """Return process peak RSS in MiB (Linux ru_maxrss is in KiB)."""
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(rss_kb) / 1024.0, 2)


@dataclass
class LatencyTracker:
    """Tracks processing latencies (ms), execution device, and validity counts across frames."""

    operator_id: str
    operator_name: str
    operator_version: str = "0.1.0"
    execution_device: str = "cpu"
    latencies_ms: list[float] = field(default_factory=list)
    validity_counts: Counter[str] = field(default_factory=Counter)
    extra_stats: dict[str, Any] = field(default_factory=dict)
    diag_interval_frames: int = field(
        default_factory=lambda: int(os.getenv("DIAG_INTERVAL_FRAMES", "0") or "0")
    )
    diag_log_alerts: bool = field(
        default_factory=lambda: (
            os.getenv("DIAG_LOG_ALERTS", "").strip().lower() in ("1", "true", "yes")
        )
    )

    def start_timer(self) -> int:
        return time.perf_counter_ns()

    def record(self, t_start_ns: int, validity: str = "ok", reason: str = "") -> float:
        elapsed_ms = (time.perf_counter_ns() - t_start_ns) / 1e6
        self.latencies_ms.append(elapsed_ms)
        self.validity_counts[validity] += 1
        n = len(self.latencies_ms)
        if self.diag_log_alerts and validity != "ok":
            alert = {
                "diag_type": "alert",
                "operator_id": self.operator_id,
                "execution_device": self.execution_device,
                "frame_count": n,
                "validity": validity,
                "error_code": VALIDITY_ERROR_CODES.get(validity, "E_UNKNOWN"),
                "reason": reason,
                "latency_ms": round(elapsed_ms, 4),
            }
            print(json.dumps(alert, ensure_ascii=False), file=sys.stderr, flush=True)
        elif self.diag_interval_frames > 0 and (n % self.diag_interval_frames == 0):
            hb = {
                "diag_type": "heartbeat",
                "operator_id": self.operator_id,
                "execution_device": self.execution_device,
                "frame_count": n,
                "last_latency_ms": round(elapsed_ms, 4),
                "peak_rss_mb": _get_peak_rss_mb(),
                "validity_counts": dict(self.validity_counts),
            }
            print(json.dumps(hb, ensure_ascii=False), file=sys.stderr, flush=True)
        return elapsed_ms

    def summary(self) -> dict[str, Any]:
        arr = np.asarray(self.latencies_ms, dtype=np.float64)
        if arr.size > 0:
            stats = {
                "count": int(arr.size),
                "min_ms": round(float(np.min(arr)), 4),
                "p50_ms": round(float(np.percentile(arr, 50)), 4),
                "mean_ms": round(float(np.mean(arr)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "p99_ms": round(float(np.percentile(arr, 99)), 4),
                "max_ms": round(float(np.max(arr)), 4),
            }
            stats["fps_p50_equiv"] = (
                round(1000.0 / stats["p50_ms"], 2) if stats["p50_ms"] > 0 else 0.0
            )
        else:
            stats = {
                "count": 0,
                "min_ms": 0.0,
                "p50_ms": 0.0,
                "mean_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
                "max_ms": 0.0,
                "fps_p50_equiv": 0.0,
            }

        return {
            "operator_id": self.operator_id,
            "operator_name": self.operator_name,
            "operator_version": self.operator_version,
            "execution_device": self.execution_device,
            "process": {
                "pid": os.getpid(),
                "peak_rss_mb": _get_peak_rss_mb(),
            },
            "platform": {
                "machine": platform.machine(),
                "python": platform.python_version(),
                "executable": sys.executable,
            },
            "latency_ms": stats,
            "validity_counts": dict(self.validity_counts),
            "extra_stats": self.extra_stats,
        }

    def save_json(self, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.summary(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return path
