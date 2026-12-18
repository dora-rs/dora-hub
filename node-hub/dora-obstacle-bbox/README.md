**English** | [简体中文](README.zh-CN.md)

# dora-obstacle-bbox

Per-cluster oriented bounding boxes and a standard obstacle list for lidar perception,
ready for DWA and planning-scene consumers. Input is the `clustered_pointcloud` emitted by
[`dora-euclidean-cluster`](../dora-euclidean-cluster) — no adapter node needed.

```
clustered_pointcloud (binary, w = cluster index)
        │
        ▼
  obstacle_bbox  ──►  ObstacleList (JSON, schema 1.0.0)
                 └─►  obstacle_bbox_info (JSON diagnostics: counts + latency)
```

## Behavior

1. **Group** — points are grouped by the cluster index carried in the 4th float. Points with
   non-finite values, negative index, index > 1,000,000 or range > `max_range` are dropped
   (per-point range drops additionally mark the cluster `truncated`).
2. **Oriented box** — the XY principal direction (PCA, as in Open3D's
   `get_oriented_bounding_box`) seeds the search; candidate headings are then taken from the
   convex hull edge directions (a minimum-area bounding rectangle always has one side flush
   with a hull edge) and refined at 0.05°. A single lidar frame only sees one or two facades,
   so the cluster hull is nearly a right triangle and all three edge-aligned rectangles have
   the *same* area — the tie is broken by the longest short side, which picks the rectangle
   that actually hugs the two facades.
3. **Filter** — clusters below `min_cluster_points`, or with a side outside
   `[min_* .. max_*]`, are dropped.
4. **Quality flags** — every obstacle carries `point_count`, `fill_ratio`, `score`, `status`
   and `flags` (`sparse` / `truncated` / `degenerate_yaw` / `thin`).
5. **Publish** — `ObstacleList` is published on **every** frame, including empty lists, so
   downstream planners can tell "no obstacle" from "no data". (`LidarRawObject` upstream
   publishes nothing on empty frames; this node deliberately differs.)

Frames or clusters are never renumbered: `id` is `"obstacle_<cluster_id>"`, `cluster_id` is
the input cluster index.

## Inputs

| Input | Type | Description |
| --- | --- | --- |
| `clustered_pointcloud` | binary, little-endian: `double timestamp` + `uint32 point_count` + `point_count × (float x, y, z, w)` | Cluster frame in meters; `w` is the 0-based cluster index. Byte-identical to `dora-euclidean-cluster`'s `clustered_pointcloud` (verified against its `decodeXyzi()`, see `pilot-1/tests/run-log.md`). |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `ObstacleList` | UTF-8 JSON, schema `1.0.0` | `{version, schema, units, header{frame_id, timestamp}, count, obstacles[]}`. Each obstacle: `id`, `cluster_id`, `shape`, `dimensions{l,w,h}`, `pose{frame_id, position, orientation, yaw}`, `footprint[4]`, `bbox_corners{x[8],y[8],z[8]}`, `centroid`, `radius`, `quality{...}`. Published every frame, may be empty. |
| `obstacle_bbox_info` | UTF-8 JSON | Per-frame counts (`input_points`, `clusters`, `obstacles`, filter/flag counters) and `obb_ms` / `total_ms`. |

Coordinates and units follow the input frame (`lidar`: x forward, y left, z up); the node does
no transforms. Lengths are meters, time is Unix epoch seconds, `pose.yaw` is radians in
`[-pi/2, pi/2)` (long side first, so `dimensions.x >= dimensions.y`), orientation is a yaw-only
unit quaternion. Full contract: [`docs/interface.md`](docs/interface.md).

### Subscribing from DWA / dora-moveit2

- **DWA**: use `footprint` (4 bottom corners, meters) as the polygon obstacle and `radius`
  (half diagonal) as the circular inflation radius; `cluster_id` is stable within a frame.
- **dora-moveit2 planning scene**: maps 1:1 to `moveit_msgs/CollisionObject` —
  `id` → `id`, `pose.position`/`pose.orientation` → `pose`, `shape: "box"` →
  `primitives[0].type = BOX`, `dimensions.x/y/z` (full extents) → `primitives[0].dimensions`.

Verification boundary: this environment has only dora 1.2.0 plus this project — the real DWA
node and dora-moveit2 node are **not** available here, so the mapping is implemented and
structurally asserted in-pipeline but **not** verified against those nodes. See
`docs/interface.md` §5.4.

## Environment variables

None. All thresholds come from the JSON config passed as `args[1]`
([`config/obstacle_bbox.json`](config/obstacle_bbox.json)):

| Key | Default | Meaning |
| --- | --- | --- |
| `frame_id` | `lidar` | `header.frame_id` / `pose.frame_id` |
| `min_cluster_points` | `10` | Clusters with fewer points are dropped |
| `max_obstacles` | `128` | Per-frame output cap (ascending `cluster_id`) |
| `max_range` | `50.0` | Points beyond this horizontal range are dropped (m) |
| `min_length` / `min_width` / `min_height` | `0.10` / `0.05` / `0.08` | Per-side lower bounds (m) |
| `max_length` / `max_width` / `max_height` | `12.0` / `6.0` / `4.0` | Per-side upper bounds (m) |
| `min_thickness` | `0.10` | Short side is padded up to this and flagged `thin` |
| `full_points` | `40` | Point count that stops the `sparse` flag |
| `voxel_size` | `0.2` | Voxel edge for `fill_ratio` (m) |
| `truncated_range_margin` | `2.0` | Cluster within this margin of `max_range` is `truncated` (m) |

## Build

Needs the **dora C node API** and **nlohmann_json** (`>= 3.2`).

```bash
# Linux: dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz → third_party/dora (include/ + lib/)
sudo apt install -y build-essential cmake ninja-build nlohmann-json3-dev
pip install dora-rs-cli==1.2.0
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT=/path/to/third_party/dora
cmake --build build --parallel
```

Windows has no MinGW build of the C API; use MSVC, or link the official MSVC library with
MinGW using the local shim described in `pilot-1/tests/run-log.md`.

Targets: `obstacle_bbox_node` (the node), `cluster_replay` (offline cluster source),
`obstacle_sink` (output sink + in-dataflow assertions). Build fails loudly if the dora C API
or nlohmann_json is missing.

## Run

```bash
# 1. replay a cluster scene (build + 4 scenes + 1 negative scene in one command)
DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
# Windows
.\pilot-1\tests\run_dora.ps1 -DoraRoot E:\path\to\dora-sdk

# 2. single scene
dora run dataflow/obstacle_bbox_s2.yml
cat dataflow/sink_output/s2/obstacle_list.jsonl

# 3. chained with euclidean_cluster (reference wiring, needs that node built)
dora run dataflow/obstacle_bbox.yml
```

`dora run` uses the dataflow file's directory (`dataflow/`) as the node working directory, so
every relative path in the yml is relative to `dataflow/`.

### Offline cluster source

`cluster_replay <clusters.txt|clusters.bin> [rate_hz] [loops]` — text lines are
`x y z cluster` (`#` comments allowed); `.bin` is the binary cluster frame. Defaults:
`rate_hz=10`, `loops=3`, timestamps from `1735689600.0` stepping 0.1 s. It emits exactly the
byte layout `dora-euclidean-cluster` produces, so the node cannot tell replay from the real
upstream.

## Tests

Acceptance runs entirely on dora: 4 synthetic scenes (single car, multi-obstacle, sparse +
filtering, dense clutter with a thin/degenerate case) plus 1 negative scene. The sink asserts
frame counts, obstacle counts, per-obstacle position / size / yaw / quality status, filter and
flag counters, JSON field completeness, quaternion normalisation, and geometric consistency of
`footprint` / `bbox_corners` against `dimensions + pose`, and prints `RESULT: PASS|FAIL`.

```bash
DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
```

Latest results (Windows 11, MSYS2 g++ 16.2.0, Release) — details in
[`pilot-1/tests/run-log.md`](pilot-1/tests/run-log.md):

| Scene | Obstacles | `obb_ms` avg / max | `total_ms` avg / max |
| --- | ---: | ---: | ---: |
| s1 single car (2232 pts) | 1 | 0.318 / 0.378 | 0.342 / 0.402 |
| s2 multi obstacles (4719 pts) | 4 | 0.817 / 0.910 | 0.877 / 0.991 |
| s3 sparse + filtering (5010 pts) | 2 | 0.747 / 0.807 | 0.801 / 0.877 |
| s4 dense clutter (4102 pts) | 4 | 0.570 / 0.578 | 0.611 / 0.619 |

Measured estimation error on the 3 regularly observed scenes: position ≤ 0.003 m, size
≤ 0.002 m, yaw ≤ 0.05°.

## Known limits / unverified

- **Single visible facade**: a target seen only from one side (head-on) has unobservable depth.
  The box is the visible rectangle padded to `min_thickness` and flagged `thin` (score x0.6).
  Multi-frame accumulation or sensor fusion is out of scope.
- **Near-square clusters**: `degenerate_yaw` is set and the heading is the tightest covering
  rectangle, which may run diagonally across the visible facades.
- **DWA / dora-moveit2**: field mapping is implemented and structurally asserted; running
  against the real consumers was not possible here.
- **Linux**: the project has no platform-specific code and `run_dora.sh` is provided, but the
  recorded run is Windows-only.
- Latency numbers are single-run on a laptop and include dora's IPC; they are indicators, not
  guarantees.

## Layout

The package is a plain node-hub node (`CMakeLists.txt`, `dora-node.yml`, `src/`, `include/`,
`config/`, `dataflow/`, `docs/`, READMEs). The acceptance material — test drivers, scene data
and the run record — lives in [`pilot-1/tests/`](pilot-1/tests/); everything outside that
folder is the shippable node.

`dataflow/obstacle_bbox_s{1,2,3,4}.yml` and `obstacle_bbox_negative.yml` reference
`../pilot-1/tests/scenarios/`, so they are test dataflows only; `dataflow/obstacle_bbox.yml`
is the portable wiring example. `pilot-1/tests/logs/` is ignored (run output only).

`node_hub_test.sh` cannot provision the dora C SDK or a C++ toolchain, so this node carries a
`.ci-skip` marker; CI covers it via `.github/workflows/cmake-node-ci.yml` (core library build
without the SDK + `dora validate`), and the replay scenes run locally.

## PR info

- Branch: `task/O-10-obstacle-bbox`
- PR title: `[O-10] Add obstacle-bbox`
- Target repo: `dora-rs/dora-hub`
- Feature map: <https://github.com/dorarobotics-dev/dora-hub/issues/26>
