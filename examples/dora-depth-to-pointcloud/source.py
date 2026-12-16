#!/usr/bin/env python3
"""Self-contained synthetic depth source for standalone dora-depth-to-pointcloud (O-04) demo."""

from __future__ import annotations

import time

import numpy as np
import pyarrow as pa
from dora import Node
from dora_depth_to_pointcloud._common import HeaderBuilder


def main() -> None:
    """Publish synthetic depth frames for the O-04 demo."""
    hb = HeaderBuilder(source="demo_depth_camera", default_frame_id="camera_depth_optical_frame")
    depth_mm = np.full((480, 640), 2500, dtype=np.uint16)
    depth_mm[:16, :] = 0  # invalid depth band

    node = Node()
    idx = 0
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT" and event["id"] == "tick":
            if idx >= 10:
                time.sleep(0.05)
                break
            meta = hb.build(
                stamp_ns=1_763_600_000_000_000_000 + idx * 33_333_333,
                extra={"width": 640, "height": 480, "encoding": "mono16", "depth_scale": 0.001},
            )
            node.send_output("depth", pa.array(depth_mm.ravel(), type=pa.uint16()), meta)
            idx += 1


if __name__ == "__main__":
    main()
