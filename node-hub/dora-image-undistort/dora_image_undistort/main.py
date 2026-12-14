"""Dora node entrypoint for O-03 Image Undistortion."""

from __future__ import annotations

import os
from pathlib import Path

import pyarrow as pa
from dora import Node

from dora_image_undistort._common import (
    HeaderBuilder,
    LatencyTracker,
    decode_image,
    encode_image,
    extract_stamp_ns,
    load_yaml_config,
)
from dora_image_undistort.core import (
    OUTPUT_ENCODINGS,
    CameraUndistorter,
    UndistortConfig,
    convert_image_encoding,
)


def main() -> None:
    default_cfg = Path(__file__).resolve().parent.parent / "config.yaml"
    raw_cfg, _ = load_yaml_config(default_cfg)
    cfg = UndistortConfig.from_dict(raw_cfg)
    env_out_enc = os.getenv("OUTPUT_ENCODING", "").strip().lower()
    if env_out_enc:
        if env_out_enc not in OUTPUT_ENCODINGS:
            raise ValueError(
                f"Unsupported OUTPUT_ENCODING '{env_out_enc}'; expected one of {OUTPUT_ENCODINGS}"
            )
        cfg.output_encoding = env_out_enc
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
                stamp_ns = extract_stamp_ns(in_meta)
                frame_id = str(in_meta.get("frame_id") or cfg.frame_id)
                raw = event["value"].to_numpy(zero_copy_only=False)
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
                    node.send_output("depth", pa.array([], type=event["value"].type), out_meta)
                    tracker.record(t0, val, rsn)
                    continue
                rect_depth = undistorter.undistort_depth(raw.reshape((cfg.height, cfg.width)))
                up_val = str(in_meta.get("validity", "ok"))
                val = "stale" if up_val == "stale" else "ok"
                rsn = str(in_meta.get("reason") or "upstream_depth_stale") if val == "stale" else ""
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
                node.send_output("depth", pa.array(rect_depth.ravel()), out_meta)
                tracker.record(t0, val, rsn)
                continue

            if event["id"] != "image":
                continue

            t0 = tracker.start_timer()
            in_meta = event.get("metadata") or {}
            stamp_ns = extract_stamp_ns(in_meta)
            frame_id = str(in_meta.get("frame_id") or cfg.frame_id)

            try:
                img, encoding = decode_image(
                    event["value"],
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
                node.send_output("image", pa.array([], type=pa.uint8()), out_meta)
                tracker.record(t0, validity, rsn)
                continue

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
                node.send_output("image", pa.array([], type=pa.uint8()), out_meta)
                tracker.record(t0, "rejected", rsn)
                continue

            up_val = str(in_meta.get("validity", "ok"))
            val = "stale" if up_val == "stale" else "ok"
            rsn = str(in_meta.get("reason") or "upstream_image_stale") if val == "stale" else ""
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
            node.send_output("image", payload, out_meta)
            tracker.record(t0, val, rsn)
    finally:
        if metrics_out:
            tracker.save_json(metrics_out)


if __name__ == "__main__":
    main()
