#!/usr/bin/env python3
"""Self-contained verification sink for standalone dora-depth-to-pointcloud (O-04) demo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from dora import Node
from dora_depth_to_pointcloud._common import (
    decode_pointcloud_xyz,
    extract_header_dict,
    validate_header,
)


def main() -> None:
    """Validate O-04 pointcloud output frames and headers."""
    node = Node()
    received = 0
    errors: list[str] = []
    last_pts = 0
    last_hdr: dict = {}
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT":
            meta = dict(event.get("metadata") or {})
            errs = validate_header(meta)
            if errs:
                errors.extend(errs)
            pts, _, _ = decode_pointcloud_xyz(event["value"], meta)
            if pts.shape[0] <= 0:
                errors.append(f"frame {received}: empty pointcloud")
            elif not bool(np.all(np.isfinite(pts))):
                errors.append(f"frame {received}: non-finite point coordinates")
            elif float(pts[:, 2].min()) < 0.1 or float(pts[:, 2].max()) > 10.0:
                errors.append(f"frame {received}: Z out of configured [0.1, 10.0] m")
            if int(meta.get("invalid_depth_count", 0)) <= 0:
                errors.append(f"frame {received}: expected invalid_depth_count > 0")
            last_pts = int(pts.shape[0])
            last_hdr = extract_header_dict(meta)
            received += 1
    out = {
        "operator": "O-04",
        "received": received,
        "last_points": last_pts,
        "header_errors": errors,
        "last_header": last_hdr,
    }
    Path("demo_output.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    assert received >= 10 and last_pts > 0 and not errors, f"Demo validation failed: {out}"


if __name__ == "__main__":
    main()
