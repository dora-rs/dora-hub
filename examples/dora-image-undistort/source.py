#!/usr/bin/env python3
"""Self-contained synthetic RGB source for standalone dora-image-undistort (O-03) demo."""

from __future__ import annotations

import time

import numpy as np
from dora import Node
from dora_image_undistort._common import HeaderBuilder, encode_image


def main() -> None:
    """Publish synthetic distorted camera frames for the O-03 demo."""
    hb = HeaderBuilder(source="demo_camera", default_frame_id="camera_color_optical_frame")
    w, h = 640, 480
    yy, xx = np.indices((h, w))
    pat = (((xx // 32) + (yy // 32)) % 2).astype(np.uint8) * 180 + 40
    img = np.ascontiguousarray(np.stack([pat, pat, 255 - pat], axis=-1), dtype=np.uint8)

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
                extra={"width": w, "height": h, "encoding": "bgr8", "primitive": "image"},
            )
            node.send_output("image", encode_image(img, "bgr8"), meta)
            idx += 1


if __name__ == "__main__":
    main()
