"""YAML configuration loader with environment variable support."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(
    default_path: Path, env_var: str = "CONFIG_PATH"
) -> tuple[dict[str, Any], Path]:
    """Load YAML config from env_var if set, otherwise from default_path."""
    override = os.getenv(env_var, "").strip()
    cfg_path = Path(override) if override else default_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in YAML config {cfg_path}, got {type(data).__name__}")
    return data, cfg_path


def normalize_camera_intrinsics_config(
    cfg: dict[str, Any],
    camera_frame: str | None = None,
) -> dict[str, Any]:
    """Normalize either flat operator config or dora-hub#7 `intrinsics.yml` format.

    Supports Issue #7 (`13.04`) format:
      contract_version: 1.0.0
      cameras:
        - frame: camera_front
          width: 640
          height: 480
          fx: 600.0
          fy: 600.0
          cx: 320.0
          cy: 240.0
          distortion: {model: plumb_bob, d: [0, 0, 0, 0, 0]}
    """
    cameras = cfg.get("cameras")
    if not isinstance(cameras, list) or not cameras:
        return cfg

    target = (camera_frame or str(cfg.get("camera_frame") or os.getenv("CAMERA", ""))).strip()
    selected = None
    if target:
        for cam in cameras:
            if isinstance(cam, dict) and str(cam.get("frame", "")) == target:
                selected = cam
                break
        if selected is None:
            available = [str(c.get("frame", "")) for c in cameras if isinstance(c, dict)]
            raise ValueError(
                f"Camera frame '{target}' not found in intrinsics.yml; available: {available}"
            )
    else:
        selected = cameras[0]
        if not isinstance(selected, dict):
            raise ValueError("First entry in intrinsics.yml 'cameras' must be a mapping")

    merged = dict(cfg)
    if selected.get("frame") and "frame_id" not in cfg:
        merged["frame_id"] = str(selected["frame"])
    for key in ("width", "height", "fx", "fy", "cx", "cy"):
        if key in selected and key not in cfg:
            merged[key] = selected[key]

    if "camera_matrix" not in merged and all(k in merged for k in ("fx", "fy", "cx", "cy")):
        fx, fy = float(merged["fx"]), float(merged["fy"])
        cx, cy = float(merged["cx"]), float(merged["cy"])
        merged["camera_matrix"] = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]

    dist = selected.get("distortion")
    if isinstance(dist, dict):
        if "camera_model" not in cfg and dist.get("model"):
            m = str(dist["model"]).lower()
            merged["camera_model"] = "fisheye" if m in ("fisheye", "equidistant") else "pinhole"
        if "distortion_coeffs" not in cfg and "d" in dist:
            merged["distortion_coeffs"] = list(dist["d"])

    return merged
