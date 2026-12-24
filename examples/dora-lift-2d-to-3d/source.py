#!/usr/bin/env python3
"""Self-contained synthetic depth + bbox source for standalone dora-lift-2d-to-3d (O-13) demo."""

from __future__ import annotations

import time

import numpy as np
import pyarrow as pa
from dora import Node
from dora_lift_2d_to_3d._common import HeaderBuilder, encode_bboxes2d


def main() -> None:
    """Publish synthetic depth and 2D detection pairs for the O-13 demo."""
    hb_d = HeaderBuilder(source="demo_depth", default_frame_id="camera_depth_optical_frame")
    hb_b = HeaderBuilder(source="demo_yolo", default_frame_id="camera_color_optical_frame")

    node = Node()
    idx = 0
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT" and event["id"] == "tick":
            if idx >= 55:
                time.sleep(0.05)
                break
            ts = 1_763_600_000_000_000_000 + idx * 33_333_333
            depth_mm = np.full((480, 640), 5000, dtype=np.uint16)
            # Inject 5 missing-depth frames (idx=5,15,25,35,45) to verify explicit low_confidence
            depth_mm[180:300, 260:380] = 0 if idx in (5, 15, 25, 35, 45) else 2000
            d_meta = hb_d.build(
                stamp_ns=ts,
                extra={"width": 640, "height": 480, "encoding": "mono16", "depth_scale": 0.001},
            )
            node.send_output("depth", pa.array(depth_mm.ravel(), type=pa.uint16()), d_meta)
            b_meta = hb_b.build(stamp_ns=ts, extra={"format": "xyxy", "primitive": "boxes2d"})
            node.send_output(
                "bbox", encode_bboxes2d([[260, 180, 380, 300]], [0.95], ["chair"]), b_meta
            )
            idx += 1


if __name__ == "__main__":
    main()
