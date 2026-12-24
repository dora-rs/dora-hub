#!/usr/bin/env python3
"""Self-contained verification sink for standalone dora-lift-2d-to-3d (O-13) demo."""

from __future__ import annotations

import json
import math
from pathlib import Path

from dora import Node
from dora_lift_2d_to_3d._common import decode_detections3d, extract_header_dict, validate_header


def main() -> None:
    """Validate O-13 3D detections, low-confidence handling, and headers."""
    node = Node()
    received = 0
    boxes3d_received = 0
    low_conf = 0
    errors: list[str] = []
    last_hdr: dict = {}
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT":
            meta = dict(event.get("metadata") or {})
            if event["id"] == "boxes3d":
                boxes3d_received += 1
                if meta.get("primitive") != "boxes3d" or meta.get("format") != "center_size":
                    errors.append(
                        f"boxes3d frame {boxes3d_received}: unexpected primitive/format metadata"
                    )
                continue
            errs = validate_header(meta)
            if errs:
                errors.extend(errs)
            dets = decode_detections3d(event["value"])
            if not dets:
                errors.append(f"frame {received}: expected detections, got empty list")
            elif any(d.item_validity == "low_confidence" for d in dets):
                low_conf += 1
                if not all(
                    d.item_reason == "depth_missing_in_bbox" and math.isnan(d.z)
                    for d in dets
                    if d.item_validity == "low_confidence"
                ):
                    errors.append(f"frame {received}: unexpected low_confidence item_reason or z")
            else:
                for d in dets:
                    if not (math.isfinite(d.x) and math.isfinite(d.y) and math.isfinite(d.z)):
                        errors.append(f"frame {received}: non-finite 3D position on ok detection")
                    elif (
                        d.label != "chair"
                        or abs(d.x) > 0.05
                        or abs(d.y) > 0.05
                        or abs(d.z - 2.0) > 0.05
                    ):
                        errors.append(
                            f"frame {received}: unexpected 3D lift ({d.label}, {d.x:.3f}, {d.y:.3f}, {d.z:.3f})"
                        )
            last_hdr = extract_header_dict(meta)
            received += 1
    out = {
        "operator": "O-13",
        "received": received,
        "boxes3d_received": boxes3d_received,
        "low_confidence": low_conf,
        "header_errors": errors,
        "last_header": last_hdr,
    }
    Path("demo_output.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    assert received >= 55 and boxes3d_received == received and low_conf == 5 and not errors, (
        f"Demo validation failed: {out}"
    )


if __name__ == "__main__":
    main()
