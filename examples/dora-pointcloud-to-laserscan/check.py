#!/usr/bin/env python3
"""Self-contained verification sink for standalone dora-pointcloud-to-laserscan (O-19) demo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from dora import Node
from dora_pointcloud_to_laserscan._common import (
    decode_laserscan,
    extract_header_dict,
    validate_header,
)


def main() -> None:
    """Validate O-19 laserscan output frames and headers."""
    node = Node()
    received = 0
    errors: list[str] = []
    bins = 0
    last_hdr: dict = {}
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT":
            meta = dict(event.get("metadata") or {})
            errs = validate_header(meta)
            if errs:
                errors.extend(errs)
            scan = decode_laserscan(event["value"], meta)
            bins = int(scan.ranges.size)
            finite = scan.ranges[np.isfinite(scan.ranges)]
            if bins != 360:
                errors.append(f"frame {received}: expected 360 bins, got {bins}")
            if finite.size == 0:
                errors.append(f"frame {received}: no finite rays")
            elif float(finite.min()) < 0.1 or float(finite.max()) > 30.0:
                errors.append(f"frame {received}: finite range out of [0.1, 30.0] m")
            if bins == 360:
                if abs(float(scan.ranges[180]) - 2.0) > 1e-4:
                    errors.append(
                        f"frame {received}: bin 180 expected 2.0 m, got {scan.ranges[180]}"
                    )
                if abs(float(scan.ranges[270]) - 3.0) > 1e-4:
                    errors.append(
                        f"frame {received}: bin 270 expected 3.0 m, got {scan.ranges[270]}"
                    )
            last_hdr = extract_header_dict(meta)
            received += 1
    out = {
        "operator": "O-19",
        "received": received,
        "ranges_size": bins,
        "header_errors": errors,
        "last_header": last_hdr,
    }
    Path("demo_output.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    assert received >= 10 and bins == 360 and not errors, f"Demo validation failed: {out}"


if __name__ == "__main__":
    main()
