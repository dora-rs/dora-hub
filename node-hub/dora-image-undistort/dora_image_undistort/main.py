"""Dora node entrypoint for O-03 Image Undistortion."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import pyarrow as pa
from dora import Node

from dora_image_undistort._common import (
    HeaderBuilder,
    LatencyTracker,
    decode_image,
    encode_image,
    extract_stamp_ns,
    load_package_yaml_config,
    parse_positive_int,
    resolve_propagated_validity,
)
from dora_image_undistort.core import (
    OUTPUT_ENCODINGS,
    CameraUndistorter,
    UndistortConfig,
    convert_image_encoding,
)


def load_runtime_config() -> UndistortConfig:
    """Load calibration from CONFIG_PATH if set, else the packaged default config.yaml."""
    raw_cfg, _ = load_package_yaml_config("dora_image_undistort", "config.yaml")
    cfg = UndistortConfig.from_dict(raw_cfg)
    env_out_enc = os.getenv("OUTPUT_ENCODING", "").strip().lower()
    if env_out_enc:
        if env_out_enc not in OUTPUT_ENCODINGS:
            raise ValueError(
                f"Unsupported OUTPUT_ENCODING '{env_out_enc}'; expected one of {OUTPUT_ENCODINGS}"
            )
        cfg.output_encoding = env_out_enc
    return cfg


def _decode_depth_frame(
    value: pa.Array,
    in_meta: dict[str, Any],
    width: int,
    height: int,
) -> tuple[np.ndarray, pa.DataType, str, str, float, int]:
    """Decode and validate a depth Arrow array against its original Arrow type and metadata."""
    pa_type = value.type
    if pa.types.is_uint16(pa_type):
        default_enc = "mono16"
        allowed_encs = {"mono16", "16uc1", "z16", "uint16"}
        default_units = "mm"
        default_scale = 0.001
        out_pa_type = pa.uint16()
        null_fill: Any = 0
    elif pa.types.is_float32(pa_type):
        default_enc = "32fc1"
        allowed_encs = {"32fc1", "float32"}
        default_units = "m"
        default_scale = 1.0
        out_pa_type = pa.float32()
        null_fill = float("nan")
    elif pa.types.is_float64(pa_type):
        default_enc = "64fc1"
        allowed_encs = {"64fc1", "float64"}
        default_units = "m"
        default_scale = 1.0
        out_pa_type = pa.float64()
        null_fill = float("nan")
    else:
        raise ValueError(
            f"Unsupported depth Arrow type '{pa_type}'; expected uint16, float32, or float64"
        )

    raw_enc = str(in_meta.get("encoding") or "").strip().lower()
    if raw_enc and raw_enc not in allowed_encs:
        raise ValueError(
            f"depth_encoding_mismatch: encoding='{raw_enc}' is incompatible with Arrow type '{pa_type}'"
        )
    encoding = raw_enc or default_enc

    raw_scale = in_meta.get("depth_scale")
    if raw_scale is not None and str(raw_scale).strip() != "":
        if isinstance(raw_scale, bool):
            raise ValueError(f"Invalid depth_scale: {raw_scale!r}")
        try:
            scale = float(raw_scale)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid depth_scale: {raw_scale!r}") from exc
        if not (math.isfinite(scale) and scale > 0.0):
            raise ValueError(f"Invalid depth_scale: {raw_scale!r}")
    else:
        scale = default_scale

    units = str(in_meta.get("units") or "").strip() or default_units

    if len(value) == 0:
        raise ValueError("Empty depth payload")

    # Check supplied width and height independently against calibrated dimensions before reshaping
    if "width" in in_meta and in_meta["width"] is not None:
        meta_w = parse_positive_int(in_meta["width"], name="depth width")
        if meta_w != width:
            raise ValueError(
                f"depth_dimension_mismatch: metadata width={meta_w} does not match calibrated width={width}"
            )
    if "height" in in_meta and in_meta["height"] is not None:
        meta_h = parse_positive_int(in_meta["height"], name="depth height")
        if meta_h != height:
            raise ValueError(
                f"depth_dimension_mismatch: metadata height={meta_h} does not match calibrated height={height}"
            )

    expected = width * height
    if len(value) != expected:
        raise ValueError(f"depth_size_mismatch: got {len(value)}, expected {expected}")

    null_count = int(value.null_count)
    arr = (
        value.fill_null(null_fill).to_numpy(zero_copy_only=False)
        if null_count > 0
        else value.to_numpy(zero_copy_only=False)
    )
    return arr.reshape((height, width)), out_pa_type, encoding, units, scale, null_count


def process_depth_event(
    value: pa.Array,
    in_meta: dict[str, Any],
    undistorter: CameraUndistorter,
    header_builder: HeaderBuilder,
    intrinsics_meta: dict[str, Any],
) -> tuple[pa.Array, dict[str, Any], str, str]:
    """Undistort a single depth event using nearest-neighbor maps and preserve upstream validity."""
    cfg = undistorter.config
    stamp_ns = extract_stamp_ns(in_meta)
    frame_id = str(in_meta.get("frame_id") or cfg.frame_id)

    up_val, up_rsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_depth")
    try:
        depth_2d, out_pa_type, encoding, units, scale, null_count = _decode_depth_frame(
            value, in_meta, cfg.width, cfg.height
        )
    except Exception as exc:
        is_empty = "Empty" in str(exc)
        if is_empty and up_val != "ok":
            val, rsn = up_val, up_rsn
        else:
            val = "missing" if is_empty else "rejected"
            rsn = str(exc)
        empty_type = (
            value.type
            if (
                pa.types.is_uint16(value.type)
                or pa.types.is_float32(value.type)
                or pa.types.is_float64(value.type)
            )
            else pa.uint16()
        )
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity=val,
            reason=rsn,
            extra={**intrinsics_meta, "width": 0, "height": 0},
            in_meta=in_meta,
        )
        return pa.array([], type=empty_type), out_meta, val, rsn

    rect_depth = undistorter.undistort_depth(depth_2d)
    val, rsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_depth")
    out_meta = header_builder.build(
        stamp_ns=stamp_ns,
        frame_id=frame_id,
        validity=val,
        reason=rsn,
        extra={
            **intrinsics_meta,
            "width": cfg.width,
            "height": cfg.height,
            "encoding": encoding,
            "units": units,
            "depth_scale": scale,
            "null_depth_count": null_count,
            "interpolation": "nearest",
        },
        in_meta=in_meta,
    )
    return pa.array(rect_depth.ravel(), type=out_pa_type), out_meta, val, rsn


def process_image_event(
    value: pa.Array,
    in_meta: dict[str, Any],
    undistorter: CameraUndistorter,
    header_builder: HeaderBuilder,
    intrinsics_meta: dict[str, Any],
) -> tuple[pa.Array, dict[str, Any], str, str]:
    """Undistort a single image event and preserve any recognized upstream degraded validity."""
    cfg = undistorter.config
    stamp_ns = extract_stamp_ns(in_meta)
    frame_id = str(in_meta.get("frame_id") or cfg.frame_id)

    up_val, up_rsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_image")
    try:
        img, encoding = decode_image(
            value,
            in_meta,
            fallback_width=cfg.width,
            fallback_height=cfg.height,
            fallback_encoding=cfg.default_input_encoding,
        )
    except Exception as exc:
        is_empty = "Empty" in str(exc)
        if is_empty and up_val != "ok":
            validity, rsn = up_val, up_rsn
        else:
            validity = "missing" if is_empty else "rejected"
            rsn = f"image_decode_error: {exc}"
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity=validity,
            reason=rsn,
            extra={
                **intrinsics_meta,
                "width": 0,
                "height": 0,
                "encoding": cfg.default_input_encoding,
                "primitive": "image",
            },
            in_meta=in_meta,
        )
        return pa.array([], type=pa.uint8()), out_meta, validity, rsn

    try:
        rectified = undistorter.undistort(img)
    except ValueError as exc:
        rsn = f"undistort_error: {exc}"
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity="rejected",
            reason=rsn,
            extra={
                **intrinsics_meta,
                "width": 0,
                "height": 0,
                "encoding": encoding,
                "primitive": "image",
            },
            in_meta=in_meta,
        )
        return pa.array([], type=pa.uint8()), out_meta, "rejected", rsn

    val, rsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_image")
    out_img, out_enc = convert_image_encoding(rectified, encoding, cfg.output_encoding)
    payload = encode_image(out_img, out_enc)
    out_meta = header_builder.build(
        stamp_ns=stamp_ns,
        frame_id=frame_id,
        validity=val,
        reason=rsn,
        extra={
            **intrinsics_meta,
            "width": int(out_img.shape[1]),
            "height": int(out_img.shape[0]),
            "encoding": out_enc,
            "primitive": "image",
            "units": "pixel",
        },
        in_meta=in_meta,
    )
    return payload, out_meta, val, rsn


def main() -> None:
    cfg = load_runtime_config()
    undistorter = CameraUndistorter(cfg)

    header_builder = HeaderBuilder(
        source=cfg.source,
        default_frame_id=cfg.frame_id,
        operator_version=cfg.operator_version,
    )
    tracker = LatencyTracker("O-03", "dora-image-undistort", cfg.operator_version)
    intrinsics_meta = undistorter.output_intrinsics_metadata()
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

            if event["id"] == "depth":
                t0 = tracker.start_timer()
                in_meta = event.get("metadata") or {}
                payload, out_meta, val, rsn = process_depth_event(
                    event["value"], in_meta, undistorter, header_builder, intrinsics_meta
                )
                node.send_output("depth", payload, out_meta)
                tracker.record(t0, val, rsn)
                continue

            if event["id"] != "image":
                continue

            t0 = tracker.start_timer()
            in_meta = event.get("metadata") or {}
            payload, out_meta, val, rsn = process_image_event(
                event["value"], in_meta, undistorter, header_builder, intrinsics_meta
            )
            node.send_output("image", payload, out_meta)
            tracker.record(t0, val, rsn)
    finally:
        if metrics_out:
            tracker.save_json(metrics_out)


if __name__ == "__main__":
    main()
