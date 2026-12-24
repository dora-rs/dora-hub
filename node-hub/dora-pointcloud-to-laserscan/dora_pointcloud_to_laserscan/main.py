"""Dora node entrypoint for O-19 PointCloud to LaserScan."""

from __future__ import annotations

import os
from typing import Any

import pyarrow as pa
from dora import Node

from dora_pointcloud_to_laserscan._common import (
    HeaderBuilder,
    LatencyTracker,
    decode_pointcloud_xyz,
    encode_laserscan,
    extract_stamp_ns,
    load_package_yaml_config,
    resolve_propagated_validity,
)
from dora_pointcloud_to_laserscan.core import PointCloudToLaserScan, PointCloudToLaserScanConfig


def load_runtime_config() -> PointCloudToLaserScanConfig:
    """Load config from CONFIG_PATH if set, else the packaged default config.yaml."""
    raw_cfg, _ = load_package_yaml_config("dora_pointcloud_to_laserscan", "config.yaml")
    return PointCloudToLaserScanConfig.from_dict(raw_cfg)


def process_pointcloud_event(
    value: pa.Array,
    in_meta: dict[str, Any],
    converter: PointCloudToLaserScan,
    header_builder: HeaderBuilder,
) -> tuple[pa.Array, dict[str, Any], str, str]:
    """Project one pointcloud event into a LaserScan and preserve upstream degraded validity."""
    cfg = converter.config
    raw_fid = str(in_meta.get("frame_id") or "").strip()
    frame_id = raw_fid if (cfg.preserve_input_frame and raw_fid) else cfg.frame_id

    up_val, up_rsn = resolve_propagated_validity(
        in_meta, default_reason_prefix="upstream_pointcloud"
    )
    try:
        pts_xyz, src_fmt, embedded_stamp_ns = decode_pointcloud_xyz(value, in_meta)
    except Exception as exc:
        stamp_ns = extract_stamp_ns(in_meta)
        empty_scan, stats = converter.convert([])
        is_empty_arr = isinstance(value, pa.Array) and len(value) == 0
        validity = up_val if (up_val != "ok" and is_empty_arr) else "rejected"
        rsn = up_rsn if (up_val != "ok" and is_empty_arr) else f"pointcloud_decode_error: {exc}"
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity=validity,
            reason=rsn,
            extra={
                "output_encoding": cfg.output_encoding,
                "units": "m,rad,s",
                "ranges_size": converter.ranges_size,
                **stats,
            },
            in_meta=in_meta,
        )
        payload = encode_laserscan(
            empty_scan,
            output_encoding=cfg.output_encoding,
            frame_id=out_meta["frame_id"],
            stamp_ns=stamp_ns,
            seq=out_meta["header_seq"],
        )
        return payload, out_meta, validity, rsn

    stamp_ns = (
        extract_stamp_ns(in_meta, fallback_now=False)
        or embedded_stamp_ns
        or extract_stamp_ns(in_meta, fallback_now=True)
    )
    scan, stats = converter.convert(pts_xyz)

    if stats["input_points"] == 0:
        if up_val != "ok":
            validity = up_val
            reason = up_rsn
        else:
            validity = "missing"
            reason = "empty_pointcloud"
    elif up_val != "ok":
        validity = up_val
        reason = up_rsn
    else:
        validity = "ok"
        reason = ""

    out_meta = header_builder.build(
        stamp_ns=stamp_ns,
        frame_id=frame_id,
        validity=validity,
        reason=reason,
        extra={
            "source_pointcloud_format": src_fmt,
            "output_encoding": cfg.output_encoding,
            "units": "m,rad,s",
            "ranges_size": converter.ranges_size,
            **stats,
        },
        in_meta=in_meta,
    )
    payload = encode_laserscan(
        scan,
        output_encoding=cfg.output_encoding,
        frame_id=out_meta["frame_id"],
        stamp_ns=stamp_ns,
        seq=out_meta["header_seq"],
    )
    return payload, out_meta, validity, reason


def main() -> None:
    cfg = load_runtime_config()
    converter = PointCloudToLaserScan(cfg)

    header_builder = HeaderBuilder(
        source=cfg.source,
        default_frame_id=cfg.frame_id,
        operator_version=cfg.operator_version,
    )
    tracker = LatencyTracker("O-19", "dora-pointcloud-to-laserscan", cfg.operator_version)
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

            if event["id"] != "pointcloud":
                continue

            t0 = tracker.start_timer()
            in_meta = event.get("metadata") or {}
            payload, out_meta, validity, reason = process_pointcloud_event(
                event["value"], in_meta, converter, header_builder
            )
            node.send_output("laserscan", payload, out_meta)
            tracker.record(t0, validity, reason)
    finally:
        if metrics_out:
            tracker.save_json(metrics_out)


if __name__ == "__main__":
    main()
