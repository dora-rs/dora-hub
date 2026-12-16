"""Dora node entrypoint for O-03 Image Undistortion."""

from __future__ import annotations

import os
from typing import Any

import pyarrow as pa
from dora import Node

from dora_image_undistort._common import (
    HeaderBuilder,
    LatencyTracker,
    decode_image,
    encode_image,
    extract_stamp_ns,
    load_package_yaml_config,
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
    raw = value.to_numpy(zero_copy_only=False)
    expected = cfg.width * cfg.height
    if raw.size != expected:
        val = "missing" if raw.size == 0 else "rejected"
        rsn = f"depth_size_mismatch: got {raw.size}, expected {expected}"
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity=val,
            reason=rsn,
            extra={**intrinsics_meta, "width": 0, "height": 0},
            in_meta=in_meta,
        )
        return pa.array([], type=value.type), out_meta, val, rsn

    rect_depth = undistorter.undistort_depth(raw.reshape((cfg.height, cfg.width)))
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
            "encoding": str(in_meta.get("encoding", "mono16")),
            "interpolation": "nearest",
        },
        in_meta=in_meta,
    )
    return pa.array(rect_depth.ravel()), out_meta, val, rsn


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

    try:
        img, encoding = decode_image(
            value,
            in_meta,
            fallback_width=cfg.width,
            fallback_height=cfg.height,
            fallback_encoding=cfg.default_input_encoding,
        )
    except Exception as exc:
        validity = "missing" if "Empty" in str(exc) else "rejected"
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
