"""Pure CPU algorithmic core for O-13 2D -> 3D Object Detection Lifting."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from dora_lift_2d_to_3d._common.config import normalize_camera_intrinsics_config
from dora_lift_2d_to_3d._common.schema import (
    BBox2D,
    Detection3D,
    parse_finite_float,
    parse_nonneg_int,
    parse_positive_int,
)


@dataclass
class Lift2DTo3DConfig:
    width: int = 640
    height: int = 480
    fx: float = 600.0
    fy: float = 600.0
    cx: float = 320.0
    cy: float = 240.0
    input_mode: str = "auto"
    depth_scale: float = 0.001
    min_depth: float = 0.1
    max_depth: float = 10.0
    roi_shrink_ratio: float = 0.6
    outlier_method: str = "iqr"
    min_valid_points: int = 10
    min_valid_ratio: float = 0.05
    sync_window_ms: float = 100.0
    max_stale_ms: float = 500.0
    exact_sync_tol_ms: float = 2.0
    max_pending_bboxes: int = 2
    buffer_size: int = 16
    frame_id: str = "camera_color_optical_frame"
    source: str = "o13_lift_2d_to_3d"
    operator_version: str = "0.1.0"

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> Lift2DTo3DConfig:
        cfg = normalize_camera_intrinsics_config(cfg)
        mode = str(cfg.get("input_mode", "auto")).lower()
        if mode not in ("depth", "pointcloud", "auto"):
            raise ValueError(f"Unsupported input_mode '{mode}'")
        outlier = str(cfg.get("outlier_method", "iqr")).lower()
        if outlier not in ("iqr", "mad", "none"):
            raise ValueError(f"Unsupported outlier_method '{outlier}'")
        try:
            width = parse_positive_int(cfg.get("width", 640), name="width")
            height = parse_positive_int(cfg.get("height", 480), name="height")
        except ValueError as exc:
            raise ValueError(f"Invalid dimensions: {exc}") from exc
        fx = parse_finite_float(cfg.get("fx", 600.0), name="fx")
        fy = parse_finite_float(cfg.get("fy", 600.0), name="fy")
        cx = parse_finite_float(cfg.get("cx", 320.0), name="cx")
        cy = parse_finite_float(cfg.get("cy", 240.0), name="cy")
        depth_scale = parse_finite_float(cfg.get("depth_scale", 0.001), name="depth_scale")
        min_d = parse_finite_float(cfg.get("min_depth", 0.1), name="min_depth")
        max_d = parse_finite_float(cfg.get("max_depth", 10.0), name="max_depth")
        shrink = parse_finite_float(cfg.get("roi_shrink_ratio", 0.6), name="roi_shrink_ratio")
        min_pts = parse_positive_int(cfg.get("min_valid_points", 10), name="min_valid_points")
        min_ratio = parse_finite_float(cfg.get("min_valid_ratio", 0.05), name="min_valid_ratio")
        sync_win = parse_finite_float(cfg.get("sync_window_ms", 100.0), name="sync_window_ms")
        raw_max_stale = parse_finite_float(cfg.get("max_stale_ms", 500.0), name="max_stale_ms")
        exact_tol = parse_finite_float(cfg.get("exact_sync_tol_ms", 2.0), name="exact_sync_tol_ms")
        max_pending = parse_nonneg_int(cfg.get("max_pending_bboxes", 2), name="max_pending_bboxes")
        buf_size = parse_positive_int(cfg.get("buffer_size", 16), name="buffer_size")

        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid dimensions: {width}x{height}")
        if not all(
            math.isfinite(v)
            for v in (
                fx,
                fy,
                cx,
                cy,
                depth_scale,
                min_d,
                max_d,
                shrink,
                min_ratio,
                sync_win,
                raw_max_stale,
                exact_tol,
            )
        ):
            raise ValueError("Configuration numeric parameters must be finite")
        if fx <= 0 or fy <= 0:
            raise ValueError(f"Focal lengths must be positive: fx={fx}, fy={fy}")
        fx32, fy32 = np.float32(fx), np.float32(fy)
        if not (np.isfinite(fx32) and fx32 > 0 and np.isfinite(fy32) and fy32 > 0):
            raise ValueError(
                f"Focal lengths must remain finite and positive in float32: fx={fx}, fy={fy}"
            )
        cx32, cy32 = np.float32(cx), np.float32(cy)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            max_u = max(abs(np.float32(0) - cx32), abs(np.float32(width - 1) - cx32)) / fx32
            max_v = max(abs(np.float32(0) - cy32), abs(np.float32(height - 1) - cy32)) / fy32
        if not (np.isfinite(max_u) and np.isfinite(max_v)):
            raise ValueError(
                f"Focal lengths produce non-finite float32 normalized rays: fx={fx}, fy={fy}"
            )
        if depth_scale <= 0:
            raise ValueError(f"depth_scale must be positive, got {depth_scale}")
        if min_d < 0 or max_d <= min_d:
            raise ValueError(f"Invalid depth bounds: min_depth={min_d}, max_depth={max_d}")
        if not (0.1 <= shrink <= 1.0):
            raise ValueError(f"roi_shrink_ratio must be in [0.1, 1.0], got {shrink}")
        if min_pts < 1 or not (0.0 <= min_ratio <= 1.0):
            raise ValueError(f"Invalid min_valid_points={min_pts} or min_valid_ratio={min_ratio}")
        if sync_win < 0 or raw_max_stale < 0 or exact_tol < 0:
            raise ValueError("Timing window parameters must be non-negative")
        if buf_size < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buf_size}")

        return cls(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            input_mode=mode,
            depth_scale=depth_scale,
            min_depth=min_d,
            max_depth=max_d,
            roi_shrink_ratio=shrink,
            outlier_method=outlier,
            min_valid_points=min_pts,
            min_valid_ratio=min_ratio,
            sync_window_ms=sync_win,
            max_stale_ms=max(raw_max_stale, sync_win),
            exact_sync_tol_ms=exact_tol,
            max_pending_bboxes=max(0, max_pending),
            buffer_size=buf_size,
            frame_id=str(cfg.get("frame_id", "camera_color_optical_frame")),
            source=str(cfg.get("source", "o13_lift_2d_to_3d")),
            operator_version=str(cfg.get("operator_version", "0.1.0")),
        )


def _filter_depth_outliers(z_vals: np.ndarray, method: str) -> np.ndarray:
    """Return boolean mask of inlier depth values."""
    if z_vals.size < 4 or method == "none":
        return np.ones(z_vals.size, dtype=bool)
    if method == "iqr":
        q25, q75 = np.percentile(z_vals, [25.0, 75.0])
        iqr = float(q75 - q25)
        if iqr <= 1e-6:
            return np.ones(z_vals.size, dtype=bool)
        lo = q25 - 1.5 * iqr
        hi = q75 + 1.5 * iqr
        mask = (z_vals >= lo) & (z_vals <= hi)
        return mask if np.any(mask) else np.ones(z_vals.size, dtype=bool)
    # MAD method
    med = float(np.median(z_vals))
    mad = float(np.median(np.abs(z_vals - med)))
    if mad <= 1e-6:
        return np.ones(z_vals.size, dtype=bool)
    mask = np.abs(z_vals - med) <= 3.0 * 1.4826 * mad
    return mask if np.any(mask) else np.ones(z_vals.size, dtype=bool)


def _summarize_frame_validity(detections: list[Detection3D]) -> tuple[str, str]:
    if not detections:
        return "ok", ""
    low_cnt = sum(1 for d in detections if d.item_validity == "low_confidence")
    rej_cnt = sum(1 for d in detections if d.item_validity == "rejected")
    if low_cnt > 0:
        return "low_confidence", f"{low_cnt}/{len(detections)}_detections_low_confidence_depth"
    if rej_cnt > 0:
        return "rejected", f"{rej_cnt}/{len(detections)}_detections_invalid_bbox"
    return "ok", ""


class Lift2DTo3DEstimator:
    """Lifts 2D bboxes into 3D positions using aligned depth maps or metric point clouds."""

    def __init__(self, config: Lift2DTo3DConfig) -> None:
        self.config = config

    def parse_intrinsics_from_metadata(
        self, meta: dict[str, Any] | None
    ) -> tuple[float, float, float, float, int, int] | None:
        """Validate candidate (fx, fy, cx, cy, w, h) from metadata without mutating config."""
        if not meta:
            return None
        cfg = self.config
        fx, fy, cx, cy, w, h = cfg.fx, cfg.fy, cfg.cx, cfg.cy, cfg.width, cfg.height

        if "camera_matrix" in meta and meta["camera_matrix"] is not None:
            k_flat = meta["camera_matrix"]
            if not isinstance(k_flat, (list, tuple)) or len(k_flat) != 9:
                raise ValueError(
                    f"Invalid metadata camera_matrix: expected 9 values, got {k_flat!r}"
                )
            if any(isinstance(k_flat[i], bool) for i in (0, 4, 2, 5)):
                raise ValueError(f"Invalid boolean in metadata camera_matrix: {k_flat!r}")
            try:
                cand = (float(k_flat[0]), float(k_flat[4]), float(k_flat[2]), float(k_flat[5]))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Non-numeric metadata camera_matrix: {exc}") from exc
            if not all(math.isfinite(v) for v in cand) or cand[0] <= 0 or cand[1] <= 0:
                raise ValueError(f"Invalid metadata camera_matrix intrinsics: {cand}")
            fx, fy, cx, cy = cand
        else:
            focal_key = "focal" if "focal" in meta and meta["focal"] is not None else "focal_length"
            if focal_key in meta and meta[focal_key] is not None:
                focal = meta[focal_key]
                if not isinstance(focal, (list, tuple)) or len(focal) < 2:
                    raise ValueError(f"Invalid metadata {focal_key}: {focal!r}")
                if isinstance(focal[0], bool) or isinstance(focal[1], bool):
                    raise ValueError(f"Invalid boolean in metadata {focal_key}: {focal!r}")
                try:
                    cfx, cfy = float(focal[0]), float(focal[1])
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Non-numeric metadata {focal_key}: {exc}") from exc
                if not (math.isfinite(cfx) and math.isfinite(cfy) and cfx > 0 and cfy > 0):
                    raise ValueError(f"Invalid metadata {focal_key}: {(cfx, cfy)}")
                fx, fy = cfx, cfy
            if "principal_point" in meta and meta["principal_point"] is not None:
                pp = meta["principal_point"]
                if not isinstance(pp, (list, tuple)) or len(pp) < 2:
                    raise ValueError(f"Invalid metadata principal_point: {pp!r}")
                if isinstance(pp[0], bool) or isinstance(pp[1], bool):
                    raise ValueError(f"Invalid boolean in metadata principal_point: {pp!r}")
                try:
                    ccx, ccy = float(pp[0]), float(pp[1])
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Non-numeric metadata principal_point: {exc}") from exc
                if not (math.isfinite(ccx) and math.isfinite(ccy)):
                    raise ValueError(f"Invalid metadata principal_point: {(ccx, ccy)}")
                cx, cy = ccx, ccy

        if ("width" in meta and meta["width"] is not None) or (
            "height" in meta and meta["height"] is not None
        ):
            mw = meta.get("width", w) if meta.get("width") is not None else w
            mh = meta.get("height", h) if meta.get("height") is not None else h
            w = parse_positive_int(mw, name="metadata width")
            h = parse_positive_int(mh, name="metadata height")

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            fx32, fy32 = np.float32(fx), np.float32(fy)
            cx32, cy32 = np.float32(cx), np.float32(cy)
            max_u = max(abs(np.float32(0) - cx32), abs(np.float32(w - 1) - cx32)) / fx32
            max_v = max(abs(np.float32(0) - cy32), abs(np.float32(h - 1) - cy32)) / fy32
        if not (np.isfinite(fx32) and fx32 > 0 and np.isfinite(fy32) and fy32 > 0):
            raise ValueError(
                f"Metadata focal lengths must remain finite and positive in float32: fx={fx}, fy={fy}"
            )
        if not (np.isfinite(max_u) and np.isfinite(max_v)):
            raise ValueError(
                f"Metadata focal lengths produce non-finite float32 rays: fx={fx}, fy={fy}"
            )
        if (fx, fy, cx, cy, w, h) == (cfg.fx, cfg.fy, cfg.cx, cfg.cy, cfg.width, cfg.height):
            return None
        return (fx, fy, cx, cy, w, h)

    def build_staged_estimator(
        self, candidate: tuple[float, float, float, float, int, int]
    ) -> Lift2DTo3DEstimator:
        """Build a staged estimator for candidate intrinsics without mutating self."""
        fx, fy, cx, cy, w, h = candidate
        return Lift2DTo3DEstimator(
            replace(self.config, fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h)
        )

    def commit_staged_estimator(self, staged: Lift2DTo3DEstimator) -> None:
        """Commit validated staged intrinsics to this estimator."""
        self.config.fx = staged.config.fx
        self.config.fy = staged.config.fy
        self.config.cx = staged.config.cx
        self.config.cy = staged.config.cy
        self.config.width = staged.config.width
        self.config.height = staged.config.height

    def update_intrinsics_from_metadata(self, meta: dict[str, Any] | None) -> bool:
        """Auto-sync effective camera intrinsics declared by O-03 metadata."""
        try:
            cand = self.parse_intrinsics_from_metadata(meta)
            if cand is None:
                return False
            staged = self.build_staged_estimator(cand)
        except ValueError:
            return False
        self.commit_staged_estimator(staged)
        return True

    def _compute_inner_roi(self, x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
        ratio = self.config.roi_shrink_ratio
        if ratio >= 0.999:
            return x1, y1, x2, y2
        bw = x2 - x1
        bh = y2 - y1
        margin_x = int(round(bw * (1.0 - ratio) * 0.5))
        margin_y = int(round(bh * (1.0 - ratio) * 0.5))
        inner_x1 = min(x2 - 1, x1 + margin_x)
        inner_x2 = max(inner_x1 + 1, x2 - margin_x)
        inner_y1 = min(y2 - 1, y1 + margin_y)
        inner_y2 = max(inner_y1 + 1, y2 - margin_y)
        return inner_x1, inner_y1, inner_x2, inner_y2

    def _estimate_from_xyz_samples(
        self,
        box: BBox2D,
        xyz: np.ndarray,
        area_pixels: int,
        *,
        box_w_px: float | None = None,
        box_h_px: float | None = None,
    ) -> Detection3D:
        cfg = self.config
        if xyz.size > 0:
            finite_rows = np.all(np.isfinite(xyz), axis=1)
            if not bool(np.all(finite_rows)):
                xyz = xyz[finite_rows]
        n_valid = int(xyz.shape[0])
        ratio = float(n_valid / max(area_pixels, 1))

        if n_valid == 0:
            return Detection3D(
                label=box.label,
                confidence=box.confidence,
                x=math.nan,
                y=math.nan,
                z=math.nan,
                size_x=math.nan,
                size_y=math.nan,
                size_z=math.nan,
                bbox_x1=box.x1,
                bbox_y1=box.y1,
                bbox_x2=box.x2,
                bbox_y2=box.y2,
                valid_depth_points=0,
                valid_depth_ratio=0.0,
                item_validity="low_confidence",
                item_reason="depth_missing_in_bbox",
            )

        inlier_mask = _filter_depth_outliers(xyz[:, 2], cfg.outlier_method)
        pts = xyz[inlier_mask]

        cx = float(np.median(pts[:, 0]))
        cy = float(np.median(pts[:, 1]))
        cz = float(np.median(pts[:, 2]))

        if pts.shape[0] >= 4:
            p05 = np.percentile(pts, 5.0, axis=0)
            p95 = np.percentile(pts, 95.0, axis=0)
            sx, sy, sz = (
                max(float(p95[0] - p05[0]), 0.02),
                max(float(p95[1] - p05[1]), 0.02),
                max(float(p95[2] - p05[2]), 0.02),
            )
        else:
            bw = box_w_px if box_w_px is not None else min(abs(box.x2 - box.x1), float(cfg.width))
            bh = box_h_px if box_h_px is not None else min(abs(box.y2 - box.y1), float(cfg.height))
            sx = max(float(bw * cz / cfg.fx), 0.02)
            sy = max(float(bh * cz / cfg.fy), 0.02)
            sz = 0.05

        if n_valid < cfg.min_valid_points or ratio < cfg.min_valid_ratio:
            item_validity = "low_confidence"
            item_reason = f"insufficient_valid_depth(pts={n_valid},ratio={ratio:.3f})"
        else:
            item_validity = "ok"
            item_reason = ""

        return Detection3D(
            label=box.label,
            confidence=box.confidence,
            x=cx,
            y=cy,
            z=cz,
            size_x=sx,
            size_y=sy,
            size_z=sz,
            bbox_x1=box.x1,
            bbox_y1=box.y1,
            bbox_x2=box.x2,
            bbox_y2=box.y2,
            valid_depth_points=n_valid,
            valid_depth_ratio=ratio,
            item_validity=item_validity,
            item_reason=item_reason,
        )

    def make_missing_depth_detections(
        self, bboxes: list[BBox2D], validity: str, reason: str
    ) -> list[Detection3D]:
        """Preserve all 2D detections with NaN 3D coordinates when depth is absent or unpaired."""
        return [
            Detection3D(
                label=b.label,
                confidence=b.confidence,
                x=math.nan,
                y=math.nan,
                z=math.nan,
                size_x=math.nan,
                size_y=math.nan,
                size_z=math.nan,
                bbox_x1=b.x1,
                bbox_y1=b.y1,
                bbox_x2=b.x2,
                bbox_y2=b.y2,
                valid_depth_points=0,
                valid_depth_ratio=0.0,
                item_validity=validity,
                item_reason=reason,
            )
            for b in bboxes
        ]

    def lift_from_depth(
        self, bboxes: list[BBox2D], depth_m: np.ndarray
    ) -> tuple[list[Detection3D], str, str]:
        """Lift 2D bboxes using an aligned HxW float32 depth map (meters)."""
        cfg = self.config
        if depth_m.ndim != 2:
            raise ValueError(f"Expected 2D depth map, got shape {depth_m.shape}")
        h, w = depth_m.shape[:2]
        if w != cfg.width or h != cfg.height:
            raise ValueError(
                f"Depth resolution mismatch: input is {w}x{h}, configured intrinsics are {cfg.width}x{cfg.height}"
            )
        detections: list[Detection3D] = []

        for box in bboxes:
            if not all(math.isfinite(v) for v in (box.x1, box.y1, box.x2, box.y2)):
                detections.append(
                    Detection3D(
                        label=box.label,
                        confidence=box.confidence,
                        x=math.nan,
                        y=math.nan,
                        z=math.nan,
                        size_x=math.nan,
                        size_y=math.nan,
                        size_z=math.nan,
                        bbox_x1=box.x1,
                        bbox_y1=box.y1,
                        bbox_x2=box.x2,
                        bbox_y2=box.y2,
                        valid_depth_points=0,
                        valid_depth_ratio=0.0,
                        item_validity="rejected",
                        item_reason="nonfinite_bbox_bounds",
                    )
                )
                continue
            x1 = max(0, min(w, int(math.floor(min(box.x1, box.x2)))))
            x2 = max(0, min(w, int(math.ceil(max(box.x1, box.x2)))))
            y1 = max(0, min(h, int(math.floor(min(box.y1, box.y2)))))
            y2 = max(0, min(h, int(math.ceil(max(box.y1, box.y2)))))

            if x2 <= x1 or y2 <= y1:
                detections.append(
                    Detection3D(
                        label=box.label,
                        confidence=box.confidence,
                        x=math.nan,
                        y=math.nan,
                        z=math.nan,
                        size_x=math.nan,
                        size_y=math.nan,
                        size_z=math.nan,
                        bbox_x1=box.x1,
                        bbox_y1=box.y1,
                        bbox_x2=box.x2,
                        bbox_y2=box.y2,
                        valid_depth_points=0,
                        valid_depth_ratio=0.0,
                        item_validity="rejected",
                        item_reason="invalid_bbox_bounds",
                    )
                )
                continue

            full_area = (x2 - x1) * (y2 - y1)
            inner_x1, inner_y1, inner_x2, inner_y2 = self._compute_inner_roi(x1, y1, x2, y2)

            def _extract_xyz(rx1: int, ry1: int, rx2: int, ry2: int) -> np.ndarray:
                patch = depth_m[ry1:ry2, rx1:rx2]
                valid = (
                    np.isfinite(patch)
                    & (patch > 0.0)
                    & (patch >= cfg.min_depth)
                    & (patch <= cfg.max_depth)
                )
                if not np.any(valid):
                    return np.empty((0, 3), dtype=np.float32)
                vv, uu = np.nonzero(valid)
                z_v = patch[vv, uu].astype(np.float32)
                u_abs = (uu + rx1).astype(np.float32)
                v_abs = (vv + ry1).astype(np.float32)
                with np.errstate(over="ignore", invalid="ignore"):
                    x_v = (u_abs - np.float32(cfg.cx)) * z_v / np.float32(cfg.fx)
                    y_v = (v_abs - np.float32(cfg.cy)) * z_v / np.float32(cfg.fy)
                return np.stack([x_v, y_v, z_v], axis=-1)

            xyz = _extract_xyz(inner_x1, inner_y1, inner_x2, inner_y2)
            roi_area = (inner_x2 - inner_x1) * (inner_y2 - inner_y1)
            if xyz.shape[0] < cfg.min_valid_points and (
                inner_x1 != x1 or inner_x2 != x2 or inner_y1 != y1 or inner_y2 != y2
            ):
                full_xyz = _extract_xyz(x1, y1, x2, y2)
                if full_xyz.shape[0] > xyz.shape[0]:
                    xyz = full_xyz
                    roi_area = full_area

            detections.append(
                self._estimate_from_xyz_samples(
                    box, xyz, roi_area, box_w_px=float(x2 - x1), box_h_px=float(y2 - y1)
                )
            )

        validity, reason = _summarize_frame_validity(detections)
        return detections, validity, reason

    def lift_from_pointcloud(
        self, bboxes: list[BBox2D], points_xyz: np.ndarray
    ) -> tuple[list[Detection3D], str, str]:
        """Lift 2D bboxes by frustum-culling and projecting O-04 metric 3D points into pixels."""
        cfg = self.config
        if not bboxes:
            return [], "ok", ""

        # Clamp all boxes upfront and build union pixel bounds for fast 3D frustum culling
        clamped: list[tuple[BBox2D, int, int, int, int, bool]] = []
        u_min_all, v_min_all = cfg.width, cfg.height
        u_max_all, v_max_all = 0, 0
        for box in bboxes:
            if not all(math.isfinite(v) for v in (box.x1, box.y1, box.x2, box.y2)):
                clamped.append((box, 0, 0, 0, 0, True))
                continue
            x1 = max(0, min(cfg.width, int(math.floor(min(box.x1, box.x2)))))
            x2 = max(0, min(cfg.width, int(math.ceil(max(box.x1, box.x2)))))
            y1 = max(0, min(cfg.height, int(math.floor(min(box.y1, box.y2)))))
            y2 = max(0, min(cfg.height, int(math.ceil(max(box.y1, box.y2)))))
            clamped.append((box, x1, y1, x2, y2, False))
            if x2 > x1 and y2 > y1:
                u_min_all = min(u_min_all, x1)
                v_min_all = min(v_min_all, y1)
                u_max_all = max(u_max_all, x2)
                v_max_all = max(v_max_all, y2)

        pts = np.asarray(points_xyz, dtype=np.float32)
        if pts.size > 0 and (pts.ndim != 2 or pts.shape[1] < 3):
            raise ValueError(f"Expected Nx3 point cloud, got shape {pts.shape}")
        if pts.size > 0 and u_max_all > u_min_all and v_max_all > v_min_all:
            # Fast multiplication-only 3D frustum cull rejects NaN/Inf, z<=0, out-of-range Z,
            # and background points before computing pixel divisions (1e-4 rad slack prevents
            # float32 rounding from dropping boundary pixels before exact u/v filtering).
            tx_min = np.float32((u_min_all - cfg.cx) / cfg.fx - 1e-4)
            tx_max = np.float32((u_max_all - cfg.cx) / cfg.fx + 1e-4)
            ty_min = np.float32((v_min_all - cfg.cy) / cfg.fy - 1e-4)
            ty_max = np.float32((v_max_all - cfg.cy) / cfg.fy + 1e-4)
            x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
            with np.errstate(over="ignore", invalid="ignore"):
                frustum = (
                    np.isfinite(x)
                    & np.isfinite(y)
                    & np.isfinite(z)
                    & (z > np.float32(0.0))
                    & (z >= np.float32(cfg.min_depth))
                    & (z <= np.float32(cfg.max_depth))
                    & (x >= tx_min * z)
                    & (x <= tx_max * z)
                    & (y >= ty_min * z)
                    & (y <= ty_max * z)
                )
            pts = pts[frustum]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                inv_z = np.float32(1.0) / pts[:, 2]
                u = np.float32(cfg.fx) * (pts[:, 0] * inv_z) + np.float32(cfg.cx)
                v = np.float32(cfg.fy) * (pts[:, 1] * inv_z) + np.float32(cfg.cy)
                uv_ok = np.isfinite(u) & np.isfinite(v)
            if not bool(np.all(uv_ok)):
                pts = pts[uv_ok]
                u = u[uv_ok]
                v = v[uv_ok]
        else:
            pts = np.empty((0, 3), dtype=np.float32)
            u = np.empty(0, dtype=np.float32)
            v = np.empty(0, dtype=np.float32)

        detections: list[Detection3D] = []
        for box, x1, y1, x2, y2, is_nonfinite in clamped:
            if is_nonfinite or x2 <= x1 or y2 <= y1:
                detections.append(
                    Detection3D(
                        label=box.label,
                        confidence=box.confidence,
                        x=math.nan,
                        y=math.nan,
                        z=math.nan,
                        size_x=math.nan,
                        size_y=math.nan,
                        size_z=math.nan,
                        bbox_x1=box.x1,
                        bbox_y1=box.y1,
                        bbox_x2=box.x2,
                        bbox_y2=box.y2,
                        valid_depth_points=0,
                        valid_depth_ratio=0.0,
                        item_validity="rejected",
                        item_reason="nonfinite_bbox_bounds"
                        if is_nonfinite
                        else "invalid_bbox_bounds",
                    )
                )
                continue

            inner_x1, inner_y1, inner_x2, inner_y2 = self._compute_inner_roi(x1, y1, x2, y2)
            mask_inner = (u >= inner_x1) & (u < inner_x2) & (v >= inner_y1) & (v < inner_y2)
            sub = pts[mask_inner]
            roi_area = (inner_x2 - inner_x1) * (inner_y2 - inner_y1)
            if sub.shape[0] < cfg.min_valid_points and (
                inner_x1 != x1 or inner_x2 != x2 or inner_y1 != y1 or inner_y2 != y2
            ):
                mask_full = (u >= x1) & (u < x2) & (v >= y1) & (v < y2)
                full_sub = pts[mask_full]
                if full_sub.shape[0] > sub.shape[0]:
                    sub = full_sub
                    roi_area = (x2 - x1) * (y2 - y1)

            detections.append(
                self._estimate_from_xyz_samples(
                    box, sub, roi_area, box_w_px=float(x2 - x1), box_h_px=float(y2 - y1)
                )
            )

        validity, reason = _summarize_frame_validity(detections)
        return detections, validity, reason

    def lift_from_masks(
        self,
        masks: np.ndarray,
        depth_m: np.ndarray,
        labels: list[str] | None = None,
        confidences: list[float] | None = None,
    ) -> tuple[list[Detection3D], str, str]:
        """Lift instance segmentation masks (O-12 SAM 2) using aligned HxW depth map (meters)."""
        cfg = self.config
        if depth_m.ndim != 2:
            raise ValueError(f"Expected 2D depth map, got shape {depth_m.shape}")
        h, w = depth_m.shape[:2]
        if w != cfg.width or h != cfg.height:
            raise ValueError(
                f"Depth resolution mismatch: input is {w}x{h}, configured intrinsics are {cfg.width}x{cfg.height}"
            )
        detections: list[Detection3D] = []
        m_count = int(masks.shape[0]) if masks.ndim == 3 else 0

        for idx in range(m_count):
            mask = masks[idx]
            label = (
                str(labels[idx])
                if labels and idx < len(labels) and labels[idx] is not None
                else f"object_{idx}"
            )
            if confidences and idx < len(confidences):
                conf = parse_finite_float(confidences[idx], name="mask confidence")
            else:
                conf = 1.0
            if mask.shape != (h, w):
                raise ValueError(f"Mask shape {mask.shape} does not match depth ({h}, {w})")
            ys, xs = np.nonzero(mask)
            if ys.size == 0:
                detections.append(
                    Detection3D(
                        label=label,
                        confidence=conf,
                        x=math.nan,
                        y=math.nan,
                        z=math.nan,
                        size_x=math.nan,
                        size_y=math.nan,
                        size_z=math.nan,
                        bbox_x1=0.0,
                        bbox_y1=0.0,
                        bbox_x2=0.0,
                        bbox_y2=0.0,
                        valid_depth_points=0,
                        valid_depth_ratio=0.0,
                        item_validity="rejected",
                        item_reason="empty_instance_mask",
                    )
                )
                continue

            box = BBox2D(
                x1=float(np.min(xs)),
                y1=float(np.min(ys)),
                x2=float(np.max(xs) + 1),
                y2=float(np.max(ys) + 1),
                confidence=conf,
                label=label,
            )
            z_vals = depth_m[ys, xs].astype(np.float32)
            valid = (
                np.isfinite(z_vals)
                & (z_vals > 0.0)
                & (z_vals >= cfg.min_depth)
                & (z_vals <= cfg.max_depth)
            )
            if np.any(valid):
                zv = z_vals[valid]
                uv = xs[valid].astype(np.float32)
                vv = ys[valid].astype(np.float32)
                with np.errstate(over="ignore", invalid="ignore"):
                    xv = (uv - np.float32(cfg.cx)) * zv / np.float32(cfg.fx)
                    yv = (vv - np.float32(cfg.cy)) * zv / np.float32(cfg.fy)
                xyz = np.stack([xv, yv, zv], axis=-1)
            else:
                xyz = np.empty((0, 3), dtype=np.float32)
            detections.append(self._estimate_from_xyz_samples(box, xyz, int(ys.size)))

        validity, reason = _summarize_frame_validity(detections)
        return detections, validity, reason
