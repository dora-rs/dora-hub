"""Unified 7-field SOW metadata header helper (SOW 4.2 Table 6).

Every operator output must populate:
  - frame_id: str (from coordinate frame dictionary)
  - child_frame: str (sub-frame for pose messages, "" otherwise)
  - stamp_ns: int (original sensor acquisition timestamp in nanoseconds)
  - header_seq: int (monotonic sequence counter)
  - source: str (operator or sensor identifier)
  - validity: one of ok, missing, stale, unpaired, low_confidence, rejected
  - reason: explanation string when validity != "ok" ("" when "ok")
"""

from __future__ import annotations

import math
import time
from typing import Any

VALIDITY_VALUES: tuple[str, ...] = (
    "ok",
    "missing",
    "stale",
    "unpaired",
    "low_confidence",
    "rejected",
)

REQUIRED_HEADER_FIELDS: tuple[str, ...] = (
    "frame_id",
    "child_frame",
    "stamp_ns",
    "header_seq",
    "source",
    "validity",
    "reason",
)

# Normalized error codes aligned with middleware SDK specification (§5.5.1.1.8.1)
VALIDITY_ERROR_CODES: dict[str, str] = {
    "ok": "E_OK",
    "missing": "E_MISSING",
    "stale": "E_STALE",
    "unpaired": "E_UNPAIRED",
    "low_confidence": "E_LOW_CONFIDENCE",
    "rejected": "E_REJECTED",
}

# Middleware correlation & E2E timing metadata keys propagated automatically across nodes
PASSTHROUGH_TRACE_FIELDS: tuple[str, ...] = (
    "task_id",
    "request_id",
    "session_id",
    "sent_wall_ns",
)


def is_frame_stale(stamp_ns: int, reference_ns: int, max_stale_ms: float) -> tuple[bool, float]:
    """Check whether stamp_ns is stale relative to reference_ns (in milliseconds)."""
    age_ms = (reference_ns - int(stamp_ns)) / 1e6
    return age_ms > float(max_stale_ms), age_ms


def resolve_propagated_validity(
    in_meta: dict[str, Any] | None,
    *,
    default_reason_prefix: str = "upstream",
) -> tuple[str, str]:
    """Preserve any recognized upstream degraded validity and reason when local processing succeeds."""
    if not in_meta:
        return "ok", ""
    up_val = str(in_meta.get("validity") or "ok").strip()
    if up_val != "ok" and up_val in VALIDITY_VALUES:
        up_reason = str(in_meta.get("reason") or "").strip()
        return up_val, up_reason or f"{default_reason_prefix}_{up_val}"
    return "ok", ""


def extract_header_dict(meta: dict[str, Any]) -> dict[str, Any]:
    """Extract all 7 SOW Table 6 header fields plus key middleware diagnostics."""
    out: dict[str, Any] = {field: meta.get(field) for field in REQUIRED_HEADER_FIELDS}
    for opt in ("execution_device", "error_code", "task_id"):
        if opt in meta:
            out[opt] = meta[opt]
    return out


def extract_stamp_ns(metadata: dict[str, Any] | None, fallback_now: bool = True) -> int:
    """Extract original acquisition timestamp (ns) from incoming metadata.

    Preserves `stamp_ns` first, falls back to `timestamp` (dora-pyrealsense convention),
    and converts seconds-float if needed.
    """
    if metadata:
        if "stamp_ns" in metadata and metadata["stamp_ns"] is not None:
            raw = metadata["stamp_ns"]
            if not isinstance(raw, bool):
                try:
                    if isinstance(raw, float):
                        if math.isfinite(raw) and raw >= 0.0:
                            return int(raw)
                    else:
                        iv = int(raw)
                        if iv >= 0:
                            return iv
                except (TypeError, ValueError, OverflowError):
                    pass
        if "timestamp" in metadata and metadata["timestamp"] is not None:
            ts = metadata["timestamp"]
            if not isinstance(ts, bool):
                try:
                    if isinstance(ts, float):
                        if math.isfinite(ts) and ts >= 0.0:
                            return int(ts * 1e9) if ts < 1e12 else int(ts)
                    else:
                        iv = int(ts)
                        if iv >= 0:
                            return iv
                except (TypeError, ValueError, OverflowError):
                    pass
    return time.time_ns() if fallback_now else 0


def _sanitize_value(value: Any) -> Any:
    """Convert Python/NumPy values to Dora-compatible metadata Parameter types."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return value
    # Handle numpy scalar types without hard import dependency
    item_fn = getattr(value, "item", None)
    if callable(item_fn) and not isinstance(value, (list, tuple, dict, bytes)):
        return _sanitize_value(item_fn())
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return []
        converted = [_sanitize_value(v) for v in value]
        if all(isinstance(v, bool) for v in converted):
            return [int(v) for v in converted]
        if all(isinstance(v, int) and not isinstance(v, bool) for v in converted):
            return [int(v) for v in converted]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in converted):
            return [float(v) for v in converted]
        return [str(v) for v in converted]
    return str(value)


def sanitize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Ensure every metadata entry is serializable by dora-rs 1.1.0."""
    cleaned: dict[str, Any] = {}
    for key, val in meta.items():
        if val is None:
            continue
        cleaned[str(key)] = _sanitize_value(val)
    return cleaned


class HeaderBuilder:
    """Stateful builder for SOW 4.2 unified message headers."""

    def __init__(
        self,
        source: str,
        default_frame_id: str,
        operator_version: str = "0.1.0",
        default_child_frame: str = "",
        execution_device: str = "cpu",
    ) -> None:
        self.source = source
        self.default_frame_id = default_frame_id
        self.operator_version = operator_version
        self.default_child_frame = default_child_frame
        self.execution_device = execution_device
        self._seq = 0

    def next_seq(self) -> int:
        seq = self._seq
        self._seq += 1
        return seq

    def build(
        self,
        *,
        stamp_ns: int,
        frame_id: str | None = None,
        child_frame: str | None = None,
        validity: str = "ok",
        reason: str = "",
        extra: dict[str, Any] | None = None,
        in_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if validity not in VALIDITY_VALUES:
            raise ValueError(f"Invalid validity '{validity}', expected one of {VALIDITY_VALUES}")
        if validity == "ok":
            reason_str = ""
        else:
            reason_str = reason.strip() if reason else f"unspecified_{validity}"

        meta: dict[str, Any] = {}
        if in_meta:
            for trace_key in PASSTHROUGH_TRACE_FIELDS:
                if trace_key in in_meta and in_meta[trace_key] is not None:
                    meta[trace_key] = in_meta[trace_key]
        if extra:
            meta.update(extra)

        meta.update(
            {
                "frame_id": frame_id if frame_id else self.default_frame_id,
                "child_frame": child_frame if child_frame is not None else self.default_child_frame,
                "stamp_ns": int(stamp_ns),
                "header_seq": self.next_seq(),
                "source": self.source,
                "validity": validity,
                "reason": reason_str,
                "error_code": VALIDITY_ERROR_CODES[validity],
                "execution_device": self.execution_device,
                "operator_version": self.operator_version,
            }
        )
        return sanitize_metadata(meta)


def validate_header(meta: dict[str, Any]) -> list[str]:
    """Validate that a metadata dict conforms strictly to SOW 4.2 Table 6."""
    errors: list[str] = [
        f"Missing required header field: {field}"
        for field in REQUIRED_HEADER_FIELDS
        if field not in meta
    ]

    if errors:
        return errors

    if not isinstance(meta["frame_id"], str) or not meta["frame_id"]:
        errors.append("frame_id must be a non-empty string")
    if not isinstance(meta["child_frame"], str):
        errors.append("child_frame must be a string")
    if not isinstance(meta["stamp_ns"], int) or meta["stamp_ns"] < 0:
        errors.append("stamp_ns must be a non-negative int")
    if not isinstance(meta["header_seq"], int) or meta["header_seq"] < 0:
        errors.append("header_seq must be a non-negative int")
    if not isinstance(meta["source"], str) or not meta["source"]:
        errors.append("source must be a non-empty string")
    validity = meta["validity"]
    if validity not in VALIDITY_VALUES:
        errors.append(f"validity '{validity}' not in {VALIDITY_VALUES}")
    elif validity != "ok" and not str(meta["reason"]).strip():
        errors.append(f"reason must be non-empty when validity is '{validity}'")
    return errors
