"""Pure CPU algorithmic core for O-19 PointCloud to LaserScan.

Line-by-line mathematical port of ros-perception/pointcloud_to_laserscan
(humble branch, BSD-3-Clause, src/pointcloud_to_laserscan_node.cpp) without
any ROS runtime dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dora_pointcloud_to_laserscan._common.schema import LaserScan, parse_finite_float


@dataclass
class PointCloudToLaserScanConfig:
    min_height: float = -0.5
    max_height: float = 1.5
    angle_min: float = -math.pi
    angle_max: float = math.pi
    angle_increment: float = math.pi / 180.0
    range_min: float = 0.1
    range_max: float = 30.0
    scan_time: float = 0.1
    use_inf: bool = True
    inf_epsilon: float = 1.0
    output_encoding: str = "arrow"
    frame_id: str = "laser_frame"
    preserve_input_frame: bool = True
    source: str = "o19_pointcloud_to_laserscan"
    operator_version: str = "0.1.0"

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> PointCloudToLaserScanConfig:
        min_h = parse_finite_float(cfg.get("min_height", -0.5), name="min_height")
        max_h = parse_finite_float(cfg.get("max_height", 1.5), name="max_height")
        ang_min = parse_finite_float(cfg.get("angle_min", -math.pi), name="angle_min")
        ang_max = parse_finite_float(cfg.get("angle_max", math.pi), name="angle_max")
        ang_inc = parse_finite_float(
            cfg.get("angle_increment", math.pi / 180.0), name="angle_increment"
        )
        r_min = parse_finite_float(cfg.get("range_min", 0.1), name="range_min")
        r_max = parse_finite_float(cfg.get("range_max", 30.0), name="range_max")
        scan_time = parse_finite_float(cfg.get("scan_time", 0.1), name="scan_time")
        inf_eps = parse_finite_float(cfg.get("inf_epsilon", 1.0), name="inf_epsilon")
        out_enc = str(cfg.get("output_encoding", "arrow")).strip().lower()

        if max_h < min_h:
            raise ValueError(f"max_height ({max_h}) must be >= min_height ({min_h})")
        if ang_max <= ang_min:
            raise ValueError(f"angle_max ({ang_max}) must be > angle_min ({ang_min})")
        if ang_inc <= 0.0:
            raise ValueError(f"angle_increment ({ang_inc}) must be > 0")
        ang_span = ang_max - ang_min
        if not math.isfinite(ang_span):
            raise ValueError(f"Derived angular span ({ang_span}) is non-finite")
        raw_bins = ang_span / ang_inc
        if not math.isfinite(raw_bins) or raw_bins < 1.0 or raw_bins > 1_000_000.0:
            raise ValueError(f"Derived ranges_size ({raw_bins}) out of valid bounds [1, 1000000]")
        derived_bins = math.ceil(raw_bins)
        if derived_bins < 1 or derived_bins > 1_000_000:
            raise ValueError(
                f"Derived ranges_size ({derived_bins}) out of valid bounds [1, 1000000]"
            )
        if r_min < 0.0 or r_max <= r_min:
            raise ValueError(f"Invalid range bounds: [{r_min}, {r_max}]")
        with np.errstate(over="ignore"):
            r_max_f32 = np.float32(r_max)
        if not np.isfinite(r_max_f32):
            raise ValueError(f"range_max must remain finite in float32, got {r_max}")
        if scan_time < 0.0 or inf_eps < 0.0:
            raise ValueError("scan_time and inf_epsilon must be non-negative")
        use_inf = bool(cfg.get("use_inf", True))
        if not use_inf:
            with np.errstate(over="ignore"):
                fill_f32 = np.float32(r_max + inf_eps)
            if not (np.isfinite(fill_f32) and fill_f32 > r_max_f32):
                raise ValueError(
                    f"range_max + inf_epsilon must remain finite and > range_max in float32 "
                    f"(got range_max={r_max}, inf_epsilon={inf_eps})"
                )
        if out_enc not in ("arrow", "json"):
            raise ValueError(f"Unsupported output_encoding '{out_enc}'; expected 'arrow' or 'json'")

        return cls(
            min_height=min_h,
            max_height=max_h,
            angle_min=ang_min,
            angle_max=ang_max,
            angle_increment=ang_inc,
            range_min=r_min,
            range_max=r_max,
            scan_time=scan_time,
            use_inf=use_inf,
            inf_epsilon=inf_eps,
            output_encoding=out_enc,
            frame_id=str(cfg.get("frame_id", "laser_frame")),
            preserve_input_frame=bool(cfg.get("preserve_input_frame", True)),
            source=str(cfg.get("source", "o19_pointcloud_to_laserscan")),
            operator_version=str(cfg.get("operator_version", "0.1.0")),
        )


class PointCloudToLaserScan:
    """Projects Nx3 float32 point clouds into a 2D LaserScan matching ROS 2 Humble."""

    def __init__(self, config: PointCloudToLaserScanConfig) -> None:
        self.config = config
        self.ranges_size = math.ceil((config.angle_max - config.angle_min) / config.angle_increment)

    def convert(self, points_xyz: np.ndarray) -> tuple[LaserScan, dict[str, int]]:
        """Convert Nx3 point cloud (meters) to LaserScan plus filtering stats."""
        cfg = self.config
        fill_val = math.inf if cfg.use_inf else (cfg.range_max + cfg.inf_epsilon)
        ranges_f64 = np.full(self.ranges_size, fill_val, dtype=np.float64)

        with np.errstate(over="ignore"):
            pts = np.asarray(points_xyz, dtype=np.float32)
        if pts.size == 0:
            scan = LaserScan(
                angle_min=cfg.angle_min,
                angle_max=cfg.angle_max,
                angle_increment=cfg.angle_increment,
                time_increment=0.0,
                scan_time=cfg.scan_time,
                range_min=cfg.range_min,
                range_max=cfg.range_max,
                ranges=ranges_f64.astype(np.float32),
                intensities=np.empty(0, dtype=np.float32),
            )
            return scan, {"input_points": 0, "projected_points": 0, "filled_bins": 0}

        if pts.ndim != 2 or pts.shape[1] < 3:
            raise ValueError(f"Expected Nx3 point cloud, got shape {pts.shape}")

        x = pts[:, 0]
        y = pts[:, 1]
        z = pts[:, 2]
        input_points = int(pts.shape[0])

        # Step 1: Reject non-finite points (NaN and +/-Inf)
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        # Step 2: Height filter in float64 (matches C++ double promotion of float z)
        z64 = z.astype(np.float64, copy=False)
        valid &= (z64 >= cfg.min_height) & (z64 <= cfg.max_height)

        if np.any(valid):
            xv = x[valid].astype(np.float64)
            yv = y[valid].astype(np.float64)

            # Step 3: Planar range in float64 (matches C++ double range = hypot(x, y))
            r = np.hypot(xv, yv)
            in_range = (r >= cfg.range_min) & (r <= cfg.range_max)

            if np.any(in_range):
                xv = xv[in_range]
                yv = yv[in_range]
                r = r[in_range]

                # Step 4: Azimuth angle in float64 (matches C++ double angle = atan2(y, x))
                a = np.arctan2(yv, xv)
                in_angle = (a >= cfg.angle_min) & (a <= cfg.angle_max)

                if np.any(in_angle):
                    a = a[in_angle]
                    r = r[in_angle]

                    # Step 5: Bin index matches C++ int index = (angle - angle_min) / angle_increment
                    idx = np.trunc((a - cfg.angle_min) / cfg.angle_increment).astype(np.int64)
                    in_bounds = (idx >= 0) & (idx < self.ranges_size)
                    idx = idx[in_bounds]
                    r = r[in_bounds]

                    # Step 6: Minimum range per ray bin
                    if idx.size > 0:
                        np.minimum.at(ranges_f64, idx, r)
                        projected_points = int(idx.size)
                        filled_bins = int(np.unique(idx).size)
                    else:
                        projected_points = 0
                        filled_bins = 0
                else:
                    projected_points = 0
                    filled_bins = 0
            else:
                projected_points = 0
                filled_bins = 0
        else:
            projected_points = 0
            filled_bins = 0

        ranges_f32 = ranges_f64.astype(np.float32)

        scan = LaserScan(
            angle_min=cfg.angle_min,
            angle_max=cfg.angle_max,
            angle_increment=cfg.angle_increment,
            time_increment=0.0,
            scan_time=cfg.scan_time,
            range_min=cfg.range_min,
            range_max=cfg.range_max,
            ranges=ranges_f32,
            intensities=np.empty(0, dtype=np.float32),
        )
        return scan, {
            "input_points": input_points,
            "projected_points": projected_points,
            "filled_bins": filled_bins,
        }
