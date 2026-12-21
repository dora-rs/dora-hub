"""Dora node entrypoint for O-04 Depth Map to Point Cloud."""

from __future__ import annotations

import os
from collections import deque
from typing import Any

import numpy as np
import pyarrow as pa
from dora import Node

from dora_depth_to_pointcloud._common import (
    HeaderBuilder,
    LatencyTracker,
    decode_depth,
    decode_image,
    encode_pointcloud_xyz,
    extract_stamp_ns,
    load_package_yaml_config,
    resolve_propagated_validity,
)
from dora_depth_to_pointcloud.core import DepthToPointCloudConfig, DepthToPointCloudConverter


def _find_matching_color_entry(
    color_buf: deque[tuple[Any, ...]],
    target_stamp_ns: int,
) -> tuple[np.ndarray | None, str, float, str, str]:
    """Return nearest buffered color frame, encoding, gap (ms), and upstream (validity, reason)."""
    if not color_buf:
        return None, "bgr8", float("inf"), "missing", ""
    best_diff = float("inf")
    best_img: np.ndarray | None = None
    best_enc = "bgr8"
    best_val = "ok"
    best_rsn = ""
    for entry in color_buf:
        ts, img, enc = entry[0], entry[1], entry[2]
        val = str(entry[3]) if len(entry) >= 4 else "ok"
        rsn = str(entry[4]) if len(entry) >= 5 else ""
        diff = abs(ts - target_stamp_ns)
        if diff <= best_diff:
            best_diff = diff
            best_img = img
            best_enc = enc
            best_val = val
            best_rsn = rsn
    return best_img, best_enc, best_diff / 1e6, best_val, best_rsn


def record_color_event(
    value: pa.Array,
    in_meta: dict[str, Any],
    cfg: DepthToPointCloudConfig,
    color_buf: deque[tuple[int, np.ndarray | None, str, str, str]],
) -> tuple[bool, str]:
    """Decode and buffer a color frame, or retain a timestamped failure placeholder."""
    ts = extract_stamp_ns(in_meta)
    img_val, img_rsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_image")
    try:
        img, enc = decode_image(
            value,
            in_meta,
            fallback_width=cfg.width,
            fallback_height=cfg.height,
        )
    except Exception as exc:
        fail_val = (
            img_val if img_val != "ok" else ("missing" if "Empty" in str(exc) else "rejected")
        )
        fail_rsn = img_rsn if img_val != "ok" else f"color_decode_error({exc})"
        color_buf.append((ts, None, "bgr8", fail_val, fail_rsn))
        return False, fail_rsn
    color_buf.append((ts, img, enc, img_val, img_rsn))
    return True, ""


def _find_matching_color(
    color_buf: deque[tuple[Any, ...]],
    target_stamp_ns: int,
) -> tuple[np.ndarray | None, str, float]:
    """Return nearest buffered color frame and its timestamp gap in milliseconds."""
    img, enc, gap_ms, _, _ = _find_matching_color_entry(color_buf, target_stamp_ns)
    return img, enc, gap_ms


def load_runtime_config() -> DepthToPointCloudConfig:
    """Load calibration from CONFIG_PATH if set, else the packaged default config.yaml."""
    raw_cfg, _ = load_package_yaml_config("dora_depth_to_pointcloud", "config.yaml")
    cfg = DepthToPointCloudConfig.from_dict(raw_cfg)
    if os.getenv("WITH_COLOR", "").strip():
        cfg.with_color = os.getenv("WITH_COLOR", "").strip().lower() in ("1", "true", "yes")
    if os.getenv("OUTPUT_FORMAT", "").strip():
        out_fmt = os.getenv("OUTPUT_FORMAT", "").strip().lower()
        cfg = DepthToPointCloudConfig.from_dict(
            {**raw_cfg, "with_color": cfg.with_color, "output_format": out_fmt}
        )
    return cfg


def process_depth_event(
    value: pa.Array,
    in_meta: dict[str, Any],
    converter: DepthToPointCloudConverter,
    header_builder: HeaderBuilder,
    color_buf: deque[tuple[Any, ...]],
    last_color_error: str = "",
) -> tuple[pa.Array, dict[str, Any], str, str]:
    """Back-project one depth event to a metric point cloud and preserve upstream validity."""
    base_cfg = converter.config
    stamp_ns = extract_stamp_ns(in_meta)
    frame_id = str(in_meta.get("frame_id") or base_cfg.frame_id)

    # Validate candidate dynamic intrinsics first without allocating ray tables
    try:
        cand = converter.parse_intrinsics_from_metadata(in_meta)
    except (ValueError, TypeError, OverflowError) as exc:
        rsn = f"invalid_metadata_intrinsics: {exc}"
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity="rejected",
            reason=rsn,
            extra={
                "primitive": "points3d",
                "point_fields": "xyz",
                "units": "m",
                "valid_point_count": 0,
                "invalid_depth_count": 0,
                "total_pixels": 0,
            },
            in_meta=in_meta,
        )
        empty_arr = encode_pointcloud_xyz(
            np.empty((0, 3), dtype=np.float32),
            output_format=base_cfg.output_format,
            seq=out_meta["header_seq"],
            stamp_ns=stamp_ns,
        )
        return empty_arr, out_meta, "rejected", rsn

    # Validate depth payload length & dimensions BEFORE allocating staged ray tables
    target_w = cand[4] if cand is not None else base_cfg.width
    target_h = cand[5] if cand is not None else base_cfg.height
    try:
        depth_m, src_dtype = decode_depth(
            value,
            in_meta,
            fallback_width=target_w,
            fallback_height=target_h,
            depth_scale=base_cfg.depth_scale,
        )
        if depth_m.shape != (target_h, target_w):
            raise ValueError(
                f"Depth resolution mismatch: input is {depth_m.shape[1]}x{depth_m.shape[0]}, "
                f"expected {target_w}x{target_h}"
            )
    except Exception as exc:
        validity = "missing" if "Empty" in str(exc) else "rejected"
        rsn = f"depth_decode_error: {exc}"
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity=validity,
            reason=rsn,
            extra={
                "primitive": "points3d",
                "point_fields": "xyz",
                "units": "m",
                "valid_point_count": 0,
                "invalid_depth_count": 0,
                "total_pixels": 0,
            },
            in_meta=in_meta,
        )
        empty_arr = encode_pointcloud_xyz(
            np.empty((0, 3), dtype=np.float32),
            output_format=base_cfg.output_format,
            seq=out_meta["header_seq"],
            stamp_ns=stamp_ns,
        )
        return empty_arr, out_meta, validity, rsn

    # Allocate staged ray tables ONLY after payload dimensions are verified; commit ONLY on accepted ok frames
    active_converter = converter
    if cand is not None:
        try:
            active_converter = converter.build_staged_converter(cand)
        except ValueError as exc:
            rsn = f"invalid_metadata_intrinsics: {exc}"
            out_meta = header_builder.build(
                stamp_ns=stamp_ns,
                frame_id=frame_id,
                validity="rejected",
                reason=rsn,
                extra={
                    "primitive": "points3d",
                    "point_fields": "xyz",
                    "units": "m",
                    "valid_point_count": 0,
                    "invalid_depth_count": 0,
                    "total_pixels": 0,
                },
                in_meta=in_meta,
            )
            empty_arr = encode_pointcloud_xyz(
                np.empty((0, 3), dtype=np.float32),
                output_format=base_cfg.output_format,
                seq=out_meta["header_seq"],
                stamp_ns=stamp_ns,
            )
            return empty_arr, out_meta, "rejected", rsn

    cfg = active_converter.config

    color_img: np.ndarray | None = None
    color_enc = "bgr8"
    color_status = "ok"
    color_reason = ""
    color_gap_ms = 0.0
    if cfg.with_color:
        cand_img, cand_enc, color_gap_ms, c_val, c_rsn = _find_matching_color_entry(
            color_buf, stamp_ns
        )
        if not color_buf:
            color_status = "unpaired"
            color_reason = (
                f"color_frame_unpaired_fallback_to_xyz; {last_color_error}"
                if last_color_error
                else "color_frame_unpaired_fallback_to_xyz"
            )
        elif color_gap_ms > cfg.max_stale_ms:
            color_status = "stale"
            color_reason = (
                f"color_frame_stale_gap_{color_gap_ms:.1f}ms_exceeds_{cfg.max_stale_ms}ms"
            )
        elif color_gap_ms > cfg.sync_window_ms:
            color_status = "unpaired"
            color_reason = (
                f"color_frame_unpaired_fallback_to_xyz; {last_color_error}"
                if last_color_error
                else "color_frame_unpaired_fallback_to_xyz"
            )
        elif cand_img is None or c_val in ("rejected", "stale", "missing"):
            # Matched a failed/empty color placeholder or a rejected/stale/missing upstream image
            color_status = c_val if c_val != "ok" else "rejected"
            color_reason = c_rsn or f"upstream_image_{color_status}"
        else:
            color_img = cand_img
            color_enc = cand_enc
            if c_val != "ok":
                color_status = c_val
                color_reason = c_rsn or f"upstream_image_{c_val}"

    try:
        res = active_converter.convert(depth_m, color_image=color_img, color_encoding=color_enc)
    except ValueError as exc:
        rsn = f"backproject_error: {exc}"
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity="rejected",
            reason=rsn,
            extra={
                "primitive": "points3d",
                "point_fields": "xyz",
                "units": "m",
                "valid_point_count": 0,
                "invalid_depth_count": 0,
            },
            in_meta=in_meta,
        )
        empty_arr = encode_pointcloud_xyz(
            np.empty((0, 3), dtype=np.float32),
            output_format=cfg.output_format,
            seq=out_meta["header_seq"],
            stamp_ns=stamp_ns,
        )
        return empty_arr, out_meta, "rejected", rsn

    up_val, up_rsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_depth")
    if res.valid_points == 0:
        validity = "missing"
        reason = "all_depth_invalid"
    elif up_val != "ok":
        validity = up_val
        reason = up_rsn
    elif color_status != "ok":
        validity = color_status
        reason = color_reason
    else:
        validity = "ok"
        reason = ""

    # Commit staged intrinsics ONLY when depth frame itself succeeded and upstream validity is ok
    if active_converter is not converter and res.valid_points > 0 and up_val == "ok":
        converter.commit_staged_converter(active_converter)

    eff_fmt = (
        "dora_xyz"
        if (cfg.output_format == "dora_xyzrgb" and res.colors_rgb is None)
        else cfg.output_format
    )
    out_meta = header_builder.build(
        stamp_ns=stamp_ns,
        frame_id=frame_id,
        validity=validity,
        reason=reason,
        extra={
            "primitive": "points3d",
            "point_fields": "xyzrgb" if eff_fmt == "dora_xyzrgb" else "xyz",
            "output_format": eff_fmt,
            "source_depth_dtype": src_dtype,
            "units": "m",
            "total_pixels": res.total_pixels,
            "valid_point_count": res.valid_points,
            "invalid_depth_count": res.invalid_points,
            "zero_or_neg_count": res.zero_or_neg_count,
            "nonfinite_count": res.nonfinite_count,
            "out_of_range_count": res.out_of_range_count,
        },
        in_meta=in_meta,
    )
    payload = encode_pointcloud_xyz(
        res.points_xyz,
        colors_rgb=res.colors_rgb,
        output_format=eff_fmt,
        seq=out_meta["header_seq"],
        stamp_ns=stamp_ns,
    )
    return payload, out_meta, validity, reason


def main() -> None:
    cfg = load_runtime_config()
    converter = DepthToPointCloudConverter(cfg)

    header_builder = HeaderBuilder(
        source=cfg.source,
        default_frame_id=cfg.frame_id,
        operator_version=cfg.operator_version,
    )
    tracker = LatencyTracker("O-04", "dora-depth-to-pointcloud", cfg.operator_version)
    color_buf: deque[tuple[int, np.ndarray | None, str, str, str]] = deque(maxlen=16)
    last_color_error = ""
    metrics_out = os.getenv("METRICS_OUT", "").strip()

    node = Node()
    try:
        for event in node:
            ev_type = event["type"]
            if ev_type == "STOP":
                break
            if ev_type == "ERROR":
                raise RuntimeError(event["error"])
            if ev_type != "INPUT":
                continue

            ev_id = event["id"]
            in_meta = event.get("metadata") or {}

            if ev_id == "image":
                if cfg.with_color:
                    ok, err_rsn = record_color_event(
                        event["value"], in_meta, converter.config, color_buf
                    )
                    if ok:
                        last_color_error = ""
                    else:
                        last_color_error = err_rsn
                        tracker.extra_stats["color_decode_errors"] = (
                            int(tracker.extra_stats.get("color_decode_errors", 0)) + 1
                        )
                continue

            if ev_id != "depth":
                continue

            t0 = tracker.start_timer()
            payload, out_meta, validity, reason = process_depth_event(
                event["value"],
                in_meta,
                converter,
                header_builder,
                color_buf,
                last_color_error=last_color_error,
            )
            node.send_output("pointcloud", payload, out_meta)
            tracker.record(t0, validity, reason)
    finally:
        if metrics_out:
            tracker.save_json(metrics_out)


if __name__ == "__main__":
    main()
