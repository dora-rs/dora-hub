#!/usr/bin/env python3
"""Self-contained verification sink for standalone dora-image-undistort (O-03) demo."""

from __future__ import annotations

import json
from pathlib import Path

from dora import Node
from dora_image_undistort._common import extract_header_dict, validate_header


def main() -> None:
    """Validate O-03 undistorted output frames and headers."""
    node = Node()
    received = 0
    errors: list[str] = []
    last_hdr: dict = {}
    for event in node:
        if event["type"] == "STOP":
            break
        if event["type"] == "INPUT":
            meta = dict(event.get("metadata") or {})
            errs = validate_header(meta)
            if errs:
                errors.extend(errs)
            last_hdr = extract_header_dict(meta)
            received += 1
    out = {
        "operator": "O-03",
        "received": received,
        "header_errors": errors,
        "last_header": last_hdr,
    }
    Path("demo_output.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    assert received >= 10 and not errors, f"Demo validation failed: {out}"


if __name__ == "__main__":
    main()
