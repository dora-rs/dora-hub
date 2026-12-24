#!/usr/bin/env python3
"""Self-contained synthetic 3D pointcloud source for standalone dora-pointcloud-to-laserscan (O-19) demo."""

from __future__ import annotations

import math
import time

import numpy as np
from dora import Node
from dora_pointcloud_to_laserscan._common import HeaderBuilder, encode_pointcloud_xyz


def main() -> None:
    """Publish synthetic 3D pointclouds for the O-19 demo."""
    hb = HeaderBuilder(source="demo_lidar", default_frame_id="lidar_link")
    rng = np.random.default_rng(7)
    angles = rng.uniform(-math.pi, math.pi, size=3600)
    radii = rng.uniform(4.0, 10.0, size=3600)
    bg_pts = np.stack(
        [radii * np.cos(angles), radii * np.sin(angles), rng.uniform(-0.3, 1.0, 3600)], axis=-1
    ).astype(np.float32)
    # Deterministic landmark points to verify exact angular binning, min-range reduction, and height filtering:
    # - (+2.0, 0.0, 0.0) -> angle=0 rad -> bin 180, range=2.0 m
    # - (0.0, +3.0, 0.0) -> angle=+pi/2 -> bin 270, range=3.0 m
    # - (+0.5, 0.0, 2.5) -> z=2.5 > max_height(1.5) -> MUST be rejected (must NOT overwrite bin 180)
    landmarks = np.array(
        [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.5, 0.0, 2.5]],
        dtype=np.float32,
    )
    pts = np.vstack([bg_pts, landmarks])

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
                stamp_ns=1_763_600_000_000_000_000 + idx * 50_000_000,
                extra={"point_fields": "xyz", "units": "m"},
            )
            node.send_output(
                "pointcloud", encode_pointcloud_xyz(pts, output_format="dora_xyz"), meta
            )
            idx += 1


if __name__ == "__main__":
    main()
