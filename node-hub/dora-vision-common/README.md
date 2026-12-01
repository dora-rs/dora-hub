# dora-vision-common

Shared code for Dora vision backend nodes such as [`dora-rcdl-detector`](../dora-rcdl-detector):

- `contract`: decoding of the `image` input (a flat UInt8 Arrow array with width, height and `bgr8`/`rgb8` encoding) and encoding of the Dora YOLO bounding-box output.
- `scheduler`: per-stream bounded queues, deadline-based admission, FIFO or weighted scheduling, and ordered results.

This is a library, not a node. A node uses it through a path dependency:

```toml
[project]
dependencies = ["dora-vision-common>=0.1,<0.2"]

[tool.uv.sources]
dora-vision-common = { path = "../dora-vision-common" }
```

Plain pip does not read `[tool.uv.sources]`, so install it explicitly first: `pip install ../dora-vision-common .`.
