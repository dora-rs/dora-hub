"""Dora node entrypoint for O-13 2D -> 3D Object Detection Lifting."""

from __future__ import annotations

import os
from collections import deque
from typing import Any

from dora import Node

from dora_lift_2d_to_3d._common import (
    HeaderBuilder,
    LatencyTracker,
    decode_bboxes2d,
    decode_depth,
    decode_masks,
    decode_pointcloud_xyz,
    encode_detections3d,
    encode_rerun_boxes3d,
    extract_stamp_ns,
    load_package_yaml_config,
    resolve_propagated_validity,
)
from dora_lift_2d_to_3d.core import Lift2DTo3DConfig, Lift2DTo3DEstimator

_INTRINSICS_META_KEYS: tuple[str, ...] = (
    "camera_matrix",
    "focal",
    "focal_length",
    "principal_point",
)


def _has_intrinsics_metadata(meta: dict[str, Any] | None) -> bool:
    return bool(meta) and any(meta.get(k) is not None for k in _INTRINSICS_META_KEYS)


def _match_nearest_full(
    buf: deque[tuple[Any, ...]],
    target_ns: int,
) -> tuple[Any | None, str, float, str, str, tuple[float, float, float, float, int, int] | None]:
    """Find closest timestamped payload; returns (payload, frame_id, diff_ms, val, reason, intr)."""
    if not buf:
        return None, "", float("inf"), "missing", "", None
    best_diff = float("inf")
    best_payload = None
    best_frame = ""
    best_val = "ok"
    best_rsn = ""
    best_intr: tuple[float, float, float, float, int, int] | None = None
    for entry in buf:
        ts, payload, fid, sval = entry[0], entry[1], entry[2], entry[3]
        srsn = str(entry[4]) if len(entry) >= 5 else ""
        sintr = entry[5] if len(entry) >= 6 else None
        diff = abs(ts - target_ns)
        if diff <= best_diff:
            best_diff = diff
            best_payload = payload
            best_frame = fid
            best_val = sval
            best_rsn = srsn
            best_intr = sintr
    return best_payload, best_frame, best_diff / 1e6, best_val, best_rsn, best_intr


def _match_nearest_entry(
    buf: deque[tuple[Any, ...]],
    target_ns: int,
) -> tuple[Any | None, str, float, str, str]:
    """Find closest timestamped payload in buffer; returns (payload, frame_id, diff_ms, val, reason)."""
    payload, fid, diff_ms, sval, srsn, _ = _match_nearest_full(buf, target_ns)
    return payload, fid, diff_ms, sval, srsn


def record_image_intrinsics(in_meta: dict[str, Any], estimator: Lift2DTo3DEstimator) -> bool:
    """Sync intrinsics from O-03 image metadata only when upstream validity is ok and valid."""
    up_val, _ = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_image")
    if up_val != "ok":
        return False
    return estimator.update_intrinsics_from_metadata(in_meta)


def record_depth_event(
    value: Any,
    in_meta: dict[str, Any],
    cfg_or_estimator: Lift2DTo3DConfig | Lift2DTo3DEstimator,
    depth_buf: deque[tuple[Any, ...]],
) -> tuple[bool, int, str]:
    """Decode and buffer a depth frame (plus optional O-03 intrinsics), or retain a failure placeholder."""
    cfg = (
        cfg_or_estimator.config
        if isinstance(cfg_or_estimator, Lift2DTo3DEstimator)
        else cfg_or_estimator
    )
    est_for_parse = (
        cfg_or_estimator
        if isinstance(cfg_or_estimator, Lift2DTo3DEstimator)
        else Lift2DTo3DEstimator(cfg)
    )
    ts = extract_stamp_ns(in_meta)
    fid = str(in_meta.get("frame_id") or "").strip() or cfg.frame_id
    sval, srsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_depth")

    depth_intr: tuple[float, float, float, float, int, int] | None = None
    fallback_w, fallback_h = cfg.width, cfg.height
    if _has_intrinsics_metadata(in_meta):
        try:
            cand = est_for_parse.parse_intrinsics_from_metadata(in_meta)
            if cand is not None:
                fallback_w, fallback_h = cand[4], cand[5]
                if sval == "ok":
                    depth_intr = cand
        except (ValueError, TypeError, OverflowError) as exc:
            fail_val = sval if sval != "ok" else "rejected"
            fail_rsn = srsn if sval != "ok" else f"invalid_depth_metadata_intrinsics: {exc}"
            depth_buf.append((ts, None, fid, fail_val, fail_rsn, None))
            return False, ts, fail_rsn

    try:
        depth_m, _ = decode_depth(
            value,
            in_meta,
            fallback_width=fallback_w,
            fallback_height=fallback_h,
            depth_scale=cfg.depth_scale,
        )
        if depth_intr is not None and depth_m.shape != (depth_intr[5], depth_intr[4]):
            raise ValueError(
                f"Depth shape {depth_m.shape[1]}x{depth_m.shape[0]} disagrees with "
                f"metadata intrinsics {depth_intr[4]}x{depth_intr[5]}"
            )
    except Exception as exc:
        fail_val = sval if sval != "ok" else ("missing" if "Empty" in str(exc) else "rejected")
        fail_rsn = srsn if sval != "ok" else f"depth_decode_error({exc})"
        depth_buf.append((ts, None, fid, fail_val, fail_rsn, None))
        return False, ts, fail_rsn
    depth_buf.append((ts, depth_m, fid, sval, srsn, depth_intr))
    return True, ts, ""


def record_pointcloud_event(
    value: Any,
    in_meta: dict[str, Any],
    cfg: Lift2DTo3DConfig,
    pc_buf: deque[tuple[Any, ...]],
) -> tuple[bool, int, str]:
    """Decode and buffer a pointcloud frame, or retain a timestamped failure placeholder."""
    fid = str(in_meta.get("frame_id") or "").strip() or cfg.frame_id
    sval, srsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_pointcloud")
    try:
        pts_xyz, _, emb_ts = decode_pointcloud_xyz(value, in_meta)
        ts = extract_stamp_ns(in_meta, fallback_now=False) or emb_ts or extract_stamp_ns(in_meta)
    except Exception as exc:
        ts = extract_stamp_ns(in_meta)
        fail_val = sval if sval != "ok" else ("missing" if "Empty" in str(exc) else "rejected")
        fail_rsn = srsn if sval != "ok" else f"pointcloud_decode_error({exc})"
        pc_buf.append((ts, None, fid, fail_val, fail_rsn, None))
        return False, ts, fail_rsn
    pc_buf.append((ts, pts_xyz, fid, sval, srsn, None))
    return True, ts, ""


def _match_nearest(
    buf: deque[tuple[Any, ...]],
    target_ns: int,
) -> tuple[Any | None, str, float, str]:
    """Find closest timestamped payload in buffer; returns (payload, frame_id, diff_ms, src_validity)."""
    payload, fid, diff_ms, sval, _ = _match_nearest_entry(buf, target_ns)
    return payload, fid, diff_ms, sval


def evaluate_bbox_lift(
    stamp_ns: int,
    in_meta: dict[str, Any],
    bboxes: list[Any],
    estimator: Lift2DTo3DEstimator,
    depth_buf: deque[tuple[Any, ...]],
    pc_buf: deque[tuple[Any, ...]],
    last_depth_error: str = "",
    last_pc_error: str = "",
) -> tuple[list[Any], str, str, str, float]:
    """Lift 2D bboxes using buffered depth/pointcloud and preserve all upstream degraded statuses."""
    active_estimator = estimator
    try:
        cand = estimator.parse_intrinsics_from_metadata(in_meta)
        if cand is not None:
            active_estimator = estimator.build_staged_estimator(cand)
    except (ValueError, TypeError, OverflowError) as exc:
        rsn = f"invalid_metadata_intrinsics: {exc}"
        return (
            estimator.make_missing_depth_detections(bboxes, "rejected", rsn),
            "rejected",
            rsn,
            "invalid_intrinsics",
            -1.0,
        )

    cfg = active_estimator.config
    used_source = "none"
    sync_diff_ms = -1.0
    detections: list[Any] = []
    validity = "ok"
    reason = ""

    up_val, up_rsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_bbox")
    if up_val != "ok":
        return (
            active_estimator.make_missing_depth_detections(bboxes, up_val, up_rsn),
            up_val,
            up_rsn,
            f"upstream_{up_val}",
            -1.0,
        )

    if cfg.input_mode in ("depth", "auto") and depth_buf:
        depth_m, _dfid, diff_ms, d_val, d_rsn, d_intr = _match_nearest_full(depth_buf, stamp_ns)
        if diff_ms <= cfg.sync_window_ms and (
            depth_m is None or d_val in ("rejected", "stale", "missing")
        ):
            eff_val = d_val if d_val != "ok" else "rejected"
            used_source = f"depth_{eff_val}"
            sync_diff_ms = diff_ms
            validity = eff_val
            reason = d_rsn or f"upstream_depth_{eff_val}"
            detections = active_estimator.make_missing_depth_detections(bboxes, eff_val, reason)
        elif depth_m is not None and diff_ms <= cfg.sync_window_ms:
            used_source = "depth"
            sync_diff_ms = diff_ms
            if active_estimator is estimator and d_intr is not None and d_val == "ok":
                active_estimator = estimator.build_staged_estimator(d_intr)
            try:
                detections, validity, reason = active_estimator.lift_from_depth(bboxes, depth_m)
            except ValueError as exc:
                used_source = "depth_rejected"
                validity = "rejected"
                reason = f"depth_lift_error: {exc}"
                detections = active_estimator.make_missing_depth_detections(
                    bboxes, "rejected", reason
                )
            else:
                if validity == "ok" and d_val != "ok":
                    validity = d_val
                    reason = d_rsn or f"upstream_depth_{d_val}"
        elif cfg.input_mode == "depth" or not pc_buf:
            sync_diff_ms = diff_ms
            if diff_ms > cfg.max_stale_ms:
                used_source = "depth_stale"
                validity = "stale"
                reason = f"depth_stale_gap_{diff_ms:.1f}ms_exceeds_{cfg.max_stale_ms}ms"
                detections = active_estimator.make_missing_depth_detections(bboxes, "stale", reason)
            else:
                used_source = "depth_unpaired"
                validity = "unpaired"
                reason = f"depth_timestamp_gap_{diff_ms:.1f}ms_exceeds_{cfg.sync_window_ms}ms"
                detections = active_estimator.make_missing_depth_detections(
                    bboxes, "low_confidence", reason
                )

    if used_source == "none" and cfg.input_mode in ("pointcloud", "auto") and pc_buf:
        pts_xyz, _pfid, diff_ms, p_val, p_rsn, _ = _match_nearest_full(pc_buf, stamp_ns)
        if diff_ms <= cfg.sync_window_ms and (
            pts_xyz is None or p_val in ("rejected", "stale", "missing")
        ):
            eff_val = p_val if p_val != "ok" else "rejected"
            used_source = f"pointcloud_{eff_val}"
            sync_diff_ms = diff_ms
            validity = eff_val
            reason = p_rsn or f"upstream_pointcloud_{eff_val}"
            detections = active_estimator.make_missing_depth_detections(bboxes, eff_val, reason)
        elif pts_xyz is not None and diff_ms <= cfg.sync_window_ms:
            used_source = "pointcloud"
            sync_diff_ms = diff_ms
            try:
                detections, validity, reason = active_estimator.lift_from_pointcloud(
                    bboxes, pts_xyz
                )
            except ValueError as exc:
                used_source = "pointcloud_rejected"
                validity = "rejected"
                reason = f"pointcloud_lift_error: {exc}"
                detections = active_estimator.make_missing_depth_detections(
                    bboxes, "rejected", reason
                )
            else:
                if validity == "ok" and p_val != "ok":
                    validity = p_val
                    reason = p_rsn or f"upstream_pointcloud_{p_val}"
        else:
            sync_diff_ms = diff_ms
            if diff_ms > cfg.max_stale_ms:
                used_source = "pointcloud_stale"
                validity = "stale"
                reason = f"pointcloud_stale_gap_{diff_ms:.1f}ms_exceeds_{cfg.max_stale_ms}ms"
                detections = active_estimator.make_missing_depth_detections(bboxes, "stale", reason)
            else:
                used_source = "pointcloud_unpaired"
                validity = "unpaired"
                reason = f"pointcloud_timestamp_gap_{diff_ms:.1f}ms_exceeds_{cfg.sync_window_ms}ms"
                detections = active_estimator.make_missing_depth_detections(
                    bboxes, "low_confidence", reason
                )

    if used_source == "none":
        validity = "missing"
        err_ctx = "; ".join(e for e in (last_depth_error, last_pc_error) if e)
        reason = (
            f"no_depth_or_pointcloud_available ({err_ctx})"
            if err_ctx
            else "no_depth_or_pointcloud_available"
        )
        detections = active_estimator.make_missing_depth_detections(
            bboxes, "low_confidence", reason
        )

    # Commit staged intrinsics ONLY when bbox & lifting succeeded cleanly
    if active_estimator is not estimator and validity == "ok":
        estimator.commit_staged_estimator(active_estimator)

    return detections, validity, reason, used_source, sync_diff_ms


def process_masks_event(
    value: Any,
    in_meta: dict[str, Any],
    estimator: Lift2DTo3DEstimator,
    header_builder: HeaderBuilder,
    depth_buf: deque[tuple[Any, ...]],
) -> tuple[Any, Any, dict[str, Any], str, str]:
    """Lift an instance masks event using buffered depth and preserve upstream validity."""
    cfg = estimator.config
    stamp_ns = extract_stamp_ns(in_meta)
    frame_id = str(in_meta.get("frame_id") or "").strip() or cfg.frame_id
    active_est = estimator
    try:
        cand = estimator.parse_intrinsics_from_metadata(in_meta)
        if cand is not None:
            active_est = estimator.build_staged_estimator(cand)
    except (ValueError, TypeError, OverflowError) as exc:
        rsn = f"invalid_metadata_intrinsics: {exc}"
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity="rejected",
            reason=rsn,
            extra={
                "depth_source": "masks",
                "detection_count": 0,
                "low_confidence_count": 0,
                "units": "m",
            },
            in_meta=in_meta,
        )
        return encode_detections3d([]), encode_rerun_boxes3d([]), out_meta, "rejected", rsn

    depth_m, _dfid, diff_ms, d_val, d_rsn, d_intr = _match_nearest_full(depth_buf, stamp_ns)
    m_val, m_rsn = resolve_propagated_validity(in_meta, default_reason_prefix="upstream_masks")
    if (
        depth_m is None
        or diff_ms > cfg.sync_window_ms
        or m_val != "ok"
        or d_val in ("rejected", "stale", "missing")
    ):
        if m_val != "ok":
            val, rsn = m_val, m_rsn
        elif not depth_buf:
            val, rsn = "missing", "no_depth_for_masks"
        elif diff_ms <= cfg.sync_window_ms and (
            depth_m is None or d_val in ("rejected", "stale", "missing")
        ):
            val = d_val if d_val != "ok" else "rejected"
            rsn = d_rsn or f"upstream_depth_{val}"
        elif diff_ms > cfg.max_stale_ms:
            val, rsn = "stale", f"depth_stale_gap_{diff_ms:.1f}ms_exceeds_{cfg.max_stale_ms}ms"
        else:
            val, rsn = (
                "unpaired",
                f"depth_timestamp_gap_{diff_ms:.1f}ms_exceeds_{cfg.sync_window_ms}ms",
            )
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity=val,
            reason=rsn,
            extra={
                "depth_source": "masks",
                "detection_count": 0,
                "low_confidence_count": 0,
                "units": "m",
            },
            in_meta=in_meta,
        )
        return encode_detections3d([]), encode_rerun_boxes3d([]), out_meta, val, rsn

    if active_est is estimator and d_intr is not None and d_val == "ok":
        active_est = estimator.build_staged_estimator(d_intr)
    try:
        masks = decode_masks(value, depth_m.shape[0], depth_m.shape[1])
        labels = in_meta.get("labels") if isinstance(in_meta.get("labels"), list) else None
        confs = in_meta.get("conf") if isinstance(in_meta.get("conf"), list) else None
        detections, validity, reason = active_est.lift_from_masks(
            masks, depth_m, labels=labels, confidences=confs
        )
    except Exception as exc:
        rsn = f"mask_lift_error: {exc}"
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity="rejected",
            reason=rsn,
            extra={
                "depth_source": "masks",
                "detection_count": 0,
                "low_confidence_count": 0,
                "units": "m",
            },
            in_meta=in_meta,
        )
        return encode_detections3d([]), encode_rerun_boxes3d([]), out_meta, "rejected", rsn

    if validity == "ok" and d_val != "ok":
        validity = d_val
        reason = d_rsn or f"upstream_depth_{d_val}"
    if active_est is not estimator and validity == "ok":
        estimator.commit_staged_estimator(active_est)
    low_conf_cnt = sum(1 for d in detections if d.item_validity == "low_confidence")
    out_meta = header_builder.build(
        stamp_ns=stamp_ns,
        frame_id=frame_id,
        validity=validity,
        reason=reason,
        extra={
            "depth_source": "depth_masks",
            "sync_diff_ms": round(diff_ms, 3),
            "detection_count": len(detections),
            "low_confidence_count": low_conf_cnt,
            "units": "m",
        },
        in_meta=in_meta,
    )
    return (
        encode_detections3d(detections),
        encode_rerun_boxes3d(detections),
        out_meta,
        validity,
        reason,
    )


def load_runtime_config() -> Lift2DTo3DConfig:
    """Load config from CONFIG_PATH if set, else the packaged default config.yaml."""
    raw_cfg, _ = load_package_yaml_config("dora_lift_2d_to_3d", "config.yaml")
    cfg = Lift2DTo3DConfig.from_dict(raw_cfg)
    if os.getenv("INPUT_MODE", "").strip():
        mode = os.getenv("INPUT_MODE", "").strip().lower()
        if mode not in ("depth", "pointcloud", "auto"):
            raise ValueError(f"Unsupported INPUT_MODE env override: {mode}")
        cfg.input_mode = mode
    return cfg


def main() -> None:
    cfg = load_runtime_config()
    estimator = Lift2DTo3DEstimator(cfg)

    header_builder = HeaderBuilder(
        source=cfg.source,
        default_frame_id=cfg.frame_id,
        operator_version=cfg.operator_version,
    )
    tracker = LatencyTracker("O-13", "dora-lift-2d-to-3d", cfg.operator_version)
    depth_buf: deque[tuple[Any, ...]] = deque(maxlen=cfg.buffer_size)
    pc_buf: deque[tuple[Any, ...]] = deque(maxlen=cfg.buffer_size)
    pending_bboxes: deque[tuple[int, str, dict[str, Any], list[Any]]] = deque()
    last_depth_error = ""
    last_pc_error = ""
    metrics_out = os.getenv("METRICS_OUT", "").strip()

    node = Node()

    def _has_exact_sync(target_ns: int) -> bool:
        if cfg.input_mode in ("depth", "auto") and depth_buf:
            _, _, diff_ms, _ = _match_nearest(depth_buf, target_ns)
            if diff_ms <= cfg.exact_sync_tol_ms:
                return True
        if cfg.input_mode in ("pointcloud", "auto") and pc_buf:
            _, _, diff_ms, _ = _match_nearest(pc_buf, target_ns)
            if diff_ms <= cfg.exact_sync_tol_ms:
                return True
        return False

    def _emit_bbox(
        stamp_ns: int, frame_id: str, in_meta: dict[str, Any], bboxes: list[Any]
    ) -> None:
        t0 = tracker.start_timer()
        detections, validity, reason, used_source, sync_diff_ms = evaluate_bbox_lift(
            stamp_ns,
            in_meta,
            bboxes,
            estimator,
            depth_buf,
            pc_buf,
            last_depth_error=last_depth_error,
            last_pc_error=last_pc_error,
        )

        low_conf_cnt = sum(1 for d in detections if d.item_validity == "low_confidence")
        out_meta = header_builder.build(
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            validity=validity,
            reason=reason,
            extra={
                "depth_source": used_source,
                "sync_diff_ms": round(sync_diff_ms, 3),
                "detection_count": len(detections),
                "low_confidence_count": low_conf_cnt,
                "units": "m",
            },
            in_meta=in_meta,
        )
        node.send_output("detections3d", encode_detections3d(detections), out_meta)

        # Also emit dora-rerun compatible boxes3d projection
        boxes3d_meta = dict(out_meta)
        boxes3d_meta["primitive"] = "boxes3d"
        boxes3d_meta["format"] = "center_size"
        node.send_output("boxes3d", encode_rerun_boxes3d(detections), boxes3d_meta)

        tracker.record(t0, validity, reason)

    def _flush_ready_pending(latest_sensor_ns: int) -> None:
        tol_ns = int(cfg.exact_sync_tol_ms * 1e6)
        while pending_bboxes:
            p_stamp = pending_bboxes[0][0]
            if _has_exact_sync(p_stamp) or latest_sensor_ns > p_stamp + tol_ns:
                item = pending_bboxes.popleft()
                _emit_bbox(*item)
            else:
                break

    try:
        for event in node:
            ev_type = event["type"]
            if ev_type == "STOP":
                while pending_bboxes:
                    _emit_bbox(*pending_bboxes.popleft())
                break
            if ev_type == "ERROR":
                raise RuntimeError(event["error"])
            if ev_type != "INPUT":
                continue

            ev_id = event["id"]
            in_meta = event.get("metadata") or {}

            if ev_id == "image":
                # Auto-sync O-03 declared intrinsics only from valid ok frames
                record_image_intrinsics(in_meta, estimator)
                continue

            if ev_id == "depth":
                ok, ts, err_rsn = record_depth_event(event["value"], in_meta, estimator, depth_buf)
                if ok:
                    last_depth_error = ""
                else:
                    last_depth_error = err_rsn
                    tracker.extra_stats["depth_decode_errors"] = (
                        int(tracker.extra_stats.get("depth_decode_errors", 0)) + 1
                    )
                if cfg.input_mode in ("depth", "auto"):
                    _flush_ready_pending(ts)
                continue

            if ev_id == "pointcloud":
                ok, ts, err_rsn = record_pointcloud_event(
                    event["value"], in_meta, estimator.config, pc_buf
                )
                if ok:
                    last_pc_error = ""
                else:
                    last_pc_error = err_rsn
                    tracker.extra_stats["pointcloud_decode_errors"] = (
                        int(tracker.extra_stats.get("pointcloud_decode_errors", 0)) + 1
                    )
                if cfg.input_mode in ("pointcloud", "auto"):
                    _flush_ready_pending(ts)
                continue

            if ev_id == "masks":
                t0 = tracker.start_timer()
                det_payload, box_payload, out_meta, validity, reason = process_masks_event(
                    event["value"], in_meta, estimator, header_builder, depth_buf
                )
                node.send_output("detections3d", det_payload, out_meta)
                boxes3d_meta = dict(out_meta, primitive="boxes3d", format="center_size")
                node.send_output("boxes3d", box_payload, boxes3d_meta)
                tracker.record(t0, validity, reason)
                continue

            if ev_id not in ("bbox", "boxes2d"):
                continue

            stamp_ns = extract_stamp_ns(in_meta)
            frame_id = str(in_meta.get("frame_id") or "").strip() or cfg.frame_id

            try:
                bboxes = decode_bboxes2d(event["value"], in_meta)
            except Exception as exc:
                t0 = tracker.start_timer()
                rsn = f"bbox_decode_error: {exc}"
                out_meta = header_builder.build(
                    stamp_ns=stamp_ns,
                    frame_id=frame_id,
                    validity="rejected",
                    reason=rsn,
                    extra={"detection_count": 0, "low_confidence_count": 0, "units": "m"},
                    in_meta=in_meta,
                )
                node.send_output("detections3d", encode_detections3d([]), out_meta)
                boxes3d_meta = dict(out_meta, primitive="boxes3d", format="center_size")
                node.send_output("boxes3d", encode_rerun_boxes3d([]), boxes3d_meta)
                tracker.record(t0, "rejected", rsn)
                continue

            bbox_up_val, _ = resolve_propagated_validity(
                in_meta, default_reason_prefix="upstream_bbox"
            )
            if bbox_up_val != "ok":
                _emit_bbox(stamp_ns, frame_id, in_meta, bboxes)
            elif cfg.max_pending_bboxes <= 0 or _has_exact_sync(stamp_ns):
                while pending_bboxes and pending_bboxes[0][0] <= stamp_ns:
                    _emit_bbox(*pending_bboxes.popleft())
                _emit_bbox(stamp_ns, frame_id, in_meta, bboxes)
            else:
                pending_bboxes.append((stamp_ns, frame_id, dict(in_meta), bboxes))
                while len(pending_bboxes) > cfg.max_pending_bboxes:
                    _emit_bbox(*pending_bboxes.popleft())
    finally:
        if metrics_out:
            tracker.save_json(metrics_out)


if __name__ == "__main__":
    main()
