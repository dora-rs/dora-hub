"""Pure NumPy vectorized core for O-04 Depth Map to 3D Point Cloud.

Produces identical metric coordinates (meters, camera optical RDF frame: X-right,
Y-down, Z-forward) to Open3D create_from_depth_image without requiring Open3D at runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dora_depth_to_pointcloud._common.config import normalize_camera_intrinsics_config

OUTPUT_FORMATS: tuple[str, ...] = ("dora_xyz", "dora_xyzrgb", "dora_nav_xyzi")


@dataclass
class DepthToPointCloudConfig:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 0.001
    min_depth: float = 0.1
    max_depth: float = 10.0
    stride: int = 1
    with_color: bool = False
    sync_window_ms: float = 50.0
    max_stale_ms: float = 500.0
    output_format: str = "dora_xyz"
    frame_id: str = "camera_depth_optical_frame"
    source: str = "o04_depth_to_pointcloud"
    operator_version: str = "0.1.0"
    allow_metadata_intrinsics: bool = False

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> DepthToPointCloudConfig:
        cfg = normalize_camera_intrinsics_config(cfg)
        width = int(cfg["width"])
        height = int(cfg["height"])
        fx = float(cfg["fx"])
        fy = float(cfg["fy"])
        cx = float(cfg["cx"])
        cy = float(cfg["cy"])
        stride = int(cfg.get("stride", 1))
        depth_scale = float(cfg.get("depth_scale", 0.001))
        min_d = float(cfg.get("min_depth", 0.1))
        max_d = float(cfg.get("max_depth", 10.0))
        sync_win = float(cfg.get("sync_window_ms", 50.0))
        raw_max_stale = float(cfg.get("max_stale_ms", 500.0))
        out_fmt = str(cfg.get("output_format", "dora_xyz")).lower()
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid dimensions: {width}x{height}")
        if not all(
            math.isfinite(v)
            for v in (fx, fy, cx, cy, depth_scale, min_d, max_d, sync_win, raw_max_stale)
        ):
            raise ValueError("Camera intrinsics and depth parameters must be finite numbers")
        if fx <= 0 or fy <= 0:
            raise ValueError(f"Focal lengths must be positive: fx={fx}, fy={fy}")
        if depth_scale <= 0:
            raise ValueError(f"depth_scale must be positive, got {depth_scale}")
        if stride < 1 or stride > width or stride > height:
            raise ValueError(
                f"stride must be in [1, min(width, height)], got {stride} for {width}x{height}"
            )
        if min_d < 0 or max_d <= min_d:
            raise ValueError(f"Invalid depth bounds: min_depth={min_d}, max_depth={max_d}")
        if sync_win < 0 or raw_max_stale < 0:
            raise ValueError("sync_window_ms and max_stale_ms must be non-negative")
        if out_fmt not in OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output_format '{out_fmt}'; expected {OUTPUT_FORMATS}")

        return cls(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            depth_scale=depth_scale,
            min_depth=min_d,
            max_depth=max_d,
            stride=stride,
            with_color=bool(cfg.get("with_color", False)),
            sync_window_ms=sync_win,
            max_stale_ms=max(raw_max_stale, sync_win),
            output_format=out_fmt,
            frame_id=str(cfg.get("frame_id", "camera_depth_optical_frame")),
            source=str(cfg.get("source", "o04_depth_to_pointcloud")),
            operator_version=str(cfg.get("operator_version", "0.1.0")),
            allow_metadata_intrinsics=bool(cfg.get("allow_metadata_intrinsics", False)),
        )


@dataclass
class PointCloudResult:
    points_xyz: np.ndarray  # (N, 3) float32 in meters
    colors_rgb: np.ndarray | None  # (N, 3) uint8 if colorized
    total_pixels: int
    valid_points: int
    invalid_points: int
    zero_or_neg_count: int
    nonfinite_count: int
    out_of_range_count: int


class DepthToPointCloudConverter:
    """Vectorized depth back-projector with precomputed normalized ray lookup tables."""

    def __init__(self, config: DepthToPointCloudConfig) -> None:
        self.config = config
        self._u_norm, self._v_norm = self._build_ray_lut(
            config.width, config.height, config.fx, config.fy, config.cx, config.cy, config.stride
        )

    def update_intrinsics_from_metadata(self, meta: dict[str, Any] | None) -> bool:
        """Optionally update camera intrinsics from metadata and rebuild ray LUT if changed."""
        if not meta or not self.config.allow_metadata_intrinsics:
            return False
        cfg = self.config
        fx, fy, cx, cy, w, h = cfg.fx, cfg.fy, cfg.cx, cfg.cy, cfg.width, cfg.height
        k_flat = meta.get("camera_matrix")
        if isinstance(k_flat, (list, tuple)) and len(k_flat) == 9:
            cand = (float(k_flat[0]), float(k_flat[4]), float(k_flat[2]), float(k_flat[5]))
            if all(math.isfinite(v) for v in cand) and cand[0] > 0 and cand[1] > 0:
                fx, fy, cx, cy = cand
        else:
            focal = meta.get("focal") or meta.get("focal_length")
            pp = meta.get("principal_point")
            if isinstance(focal, (list, tuple)) and len(focal) >= 2:
                cfx, cfy = float(focal[0]), float(focal[1])
                if math.isfinite(cfx) and math.isfinite(cfy) and cfx > 0 and cfy > 0:
                    fx, fy = cfx, cfy
            if isinstance(pp, (list, tuple)) and len(pp) >= 2:
                ccx, ccy = float(pp[0]), float(pp[1])
                if math.isfinite(ccx) and math.isfinite(ccy):
                    cx, cy = ccx, ccy
        mw, mh = meta.get("width"), meta.get("height")
        if isinstance(mw, int) and mw > 0 and isinstance(mh, int) and mh > 0:
            w, h = mw, mh

        if (fx, fy, cx, cy, w, h) != (cfg.fx, cfg.fy, cfg.cx, cfg.cy, cfg.width, cfg.height):
            cfg.fx, cfg.fy, cfg.cx, cfg.cy, cfg.width, cfg.height = fx, fy, cx, cy, w, h
            self._u_norm, self._v_norm = self._build_ray_lut(w, h, fx, fy, cx, cy, cfg.stride)
            return True
        return False

    @staticmethod
    def _build_ray_lut(
        width: int, height: int, fx: float, fy: float, cx: float, cy: float, stride: int
    ) -> tuple[np.ndarray, np.ndarray]:
        u = np.arange(0, width, stride, dtype=np.float32)
        v = np.arange(0, height, stride, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        u_norm = ((uu - np.float32(cx)) / np.float32(fx)).astype(np.float32)
        v_norm = ((vv - np.float32(cy)) / np.float32(fy)).astype(np.float32)
        return u_norm, v_norm

    def convert(
        self,
        depth_m: np.ndarray,
        color_image: np.ndarray | None = None,
        color_encoding: str = "bgr8",
    ) -> PointCloudResult:
        """Back-project HxW float32 depth map (meters) to Nx3 float32 points (meters)."""
        cfg = self.config
        if depth_m.ndim != 2:
            raise ValueError(f"Expected 2D depth map, got shape {depth_m.shape}")
        h, w = depth_m.shape
        if w != cfg.width or h != cfg.height:
            raise ValueError(
                f"Depth resolution mismatch: input is {w}x{h}, configured is {cfg.width}x{cfg.height}"
            )

        z = depth_m[:: cfg.stride, :: cfg.stride].astype(np.float32, copy=False)
        total_pixels = int(z.size)

        finite_mask = np.isfinite(z)
        nonfinite_count = int(total_pixels - int(np.count_nonzero(finite_mask)))

        pos_mask = finite_mask & (z > 0.0)
        zero_or_neg_count = int(np.count_nonzero(finite_mask & (z <= 0.0)))

        valid_mask = pos_mask & (z >= np.float32(cfg.min_depth)) & (z <= np.float32(cfg.max_depth))
        valid_points = int(np.count_nonzero(valid_mask))
        out_of_range_count = int(np.count_nonzero(pos_mask) - valid_points)
        invalid_points = total_pixels - valid_points

        if valid_points == 0:
            empty_pts = np.empty((0, 3), dtype=np.float32)
            empty_col = np.empty((0, 3), dtype=np.uint8) if color_image is not None else None
            return PointCloudResult(
                points_xyz=empty_pts,
                colors_rgb=empty_col,
                total_pixels=total_pixels,
                valid_points=0,
                invalid_points=invalid_points,
                zero_or_neg_count=zero_or_neg_count,
                nonfinite_count=nonfinite_count,
                out_of_range_count=out_of_range_count,
            )

        points_xyz = np.empty((valid_points, 3), dtype=np.float32)
        z_v = z[valid_mask]
        np.multiply(self._u_norm[valid_mask], z_v, out=points_xyz[:, 0])
        np.multiply(self._v_norm[valid_mask], z_v, out=points_xyz[:, 1])
        points_xyz[:, 2] = z_v

        colors_rgb: np.ndarray | None = None
        if color_image is not None:
            if (
                color_image.ndim != 3
                or color_image.shape[0] != h
                or color_image.shape[1] != w
                or color_image.shape[2] != 3
            ):
                raise ValueError(
                    f"Aligned color image shape {color_image.shape} does not match depth ({h}, {w}, 3)"
                )
            col_sub = color_image[:: cfg.stride, :: cfg.stride, :]
            picked = col_sub[valid_mask]
            if color_encoding.lower() == "bgr8":
                colors_rgb = np.ascontiguousarray(picked[:, ::-1], dtype=np.uint8)
            else:
                colors_rgb = np.ascontiguousarray(picked, dtype=np.uint8)

        return PointCloudResult(
            points_xyz=points_xyz,
            colors_rgb=colors_rgb,
            total_pixels=total_pixels,
            valid_points=valid_points,
            invalid_points=invalid_points,
            zero_or_neg_count=zero_or_neg_count,
            nonfinite_count=nonfinite_count,
            out_of_range_count=out_of_range_count,
        )
