**English** | [简体中文](README.zh-CN.md)

# dora-euclidean-cluster

Euclidean clustering and Hough-OBB bounding boxes for lidar point clouds, ported from
Autoware's `perception/euclidean_cluster` to a standalone dora node.

## Behavior

Two stages, ported line by line from the original node (the algorithm is unchanged):

1. **Polar grid clustering** (`src/polar_grid_cluster.cpp`) — points are binned into a
   polar grid (`polar_angle_deg` = 1°, `polar_range_size` = 0.25 m), points beyond
   `max_range` (50 m) or above `max_z_height` (0.7 m) are dropped, then 4-connected
   components are labelled on the grid (the azimuth axis wraps around). Clusters with
   fewer than `min_cluster_points` (default 11, the original hard-coded constant) or
   more than `max_cluster_points` (default 0 = unlimited) points are discarded.
2. **Hough oriented bounding box** (`src/bounding_box.cpp`) — each cluster is rasterized
   at 0.1 m, the dominant heading is estimated with a Hough vote, the extent is measured
   in that rotated frame and reported as 8 corner points plus `lwh`. Clusters above 600
   points are subsampled; when no heading wins the vote the original `idx_max = -1`
   fallback is kept.

`src/pipeline.cpp` applies the original post-filters in the original order: top-view area
> 30 m², aspect ratio > 4 with width < 0.1 m, all three sides < 0.4 m, any side < 0.1 m.
Frames without surviving clusters publish no `LidarRawObject` (as upstream), while
`clustered_pointcloud` is published every frame (possibly empty).

## Inputs

| Input | Type | Description |
| --- | --- | --- |
| `pointcloud` | binary, little-endian: `double timestamp` + `uint32 point_count` + `point_count × (float x, y, z, w)` | Lidar frame in meters; `w` carries intensity (ignored by the clustering). Same layout as dora-nav's driver / `pointcloud_transform`. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `LidarRawObject` | UTF-8 JSON (`version: "1.0.0"`) | `{version, header{frame_id, timestamp}, objs[{bbox_point{x[],y[],z[]}, lwh{x,y,z}, x_pos, y_pos, z_pos}]}`. Not published when no cluster survives. |
| `clustered_pointcloud` | same binary layout as the input | All points of the surviving clusters; `w` is the cluster index (0-based), so downstream nodes can colour by label. Published every frame. |

Coordinates and units follow the input frame (`lidar`: x forward, y left, z up); the node
does no transforms. Lengths are meters, time is Unix epoch seconds, the internal heading
is radians. See [`docs/interface.md`](docs/interface.md) for the full contract.

### Message boundary (#113 / #114)

dora 1.x moves Arrow IPC between nodes, but both payloads here stay raw bytes / UTF-8 text
(see `docs/interface.md` §3 and §5), so `dora-node.yml` deliberately omits `type`: dora
1.1/1.2 have no registered pointcloud or JSON type, and an invented one fails
`dora validate --node-manifest`. The Arrow struct introduced in #113 has a different memory
layout, so handing its buffers straight to this node would decode at the wrong offsets — a
compatible input or adapter is tracked in #114. This node does not change its wire format;
the replay dataflows and `object_sink` remain the acceptance path.

## Environment variables

None. All thresholds come from the JSON config passed as `args[1]`
([`config/euclidean_cluster.json`](config/euclidean_cluster.json)):

| Key | Default | Meaning |
| --- | --- | --- |
| `frame_id` | `lidar` | `header.frame_id` of the JSON output |
| `polar_angle_deg` | `1.0` | Azimuth bin size (degrees) |
| `polar_range_size` | `0.25` | Radial bin size (meters) |
| `max_range` | `50.0` | Points beyond this radius are dropped |
| `max_z_height` | `0.7` | Points above this height are dropped |
| `min_cluster_points` | `11` | Minimum cluster size (upstream constant) |
| `max_cluster_points` | `0` | Maximum cluster size, `0` = unlimited (upstream behavior) |

## Usage

Build first (see [Build](#build)), then wire the built executables:

```yaml
nodes:
  - id: lidar_replay                                  # or your real lidar driver
    path: ../build/pointcloud_replay
    args: ../tests/scenarios/scenario_02_multi_range.pcd 10 3
    outputs:
      - pointcloud
  - id: euclidean_cluster
    path: ../build/euclidean_cluster_node
    args: ../config/euclidean_cluster.json
    inputs:
      pointcloud: lidar_replay/pointcloud
    outputs:
      - LidarRawObject
      - clustered_pointcloud
  - id: object_sink
    path: ../build/object_sink
    args: sink_output/s2 --expect-frames 3 --expect-objects-per-frame 3 --expect-cloud-frames 3 --expect-points 501
    inputs:
      LidarRawObject: euclidean_cluster/LidarRawObject
      clustered_pointcloud: euclidean_cluster/clustered_pointcloud
```

Ready-to-run dataflows live in [`dataflow/`](dataflow):

| Dataflow | Input | Purpose |
| --- | --- | --- |
| `euclidean_cluster_s1.yml` | PCD replay (single target, 5 m) | acceptance scenario 1 |
| `euclidean_cluster_s2.yml` | PCD replay (3 targets at 6/14/25 m) | acceptance scenario 2 |
| `euclidean_cluster_s3.yml` | PCD replay (sparse target + filtered branches) | acceptance scenario 3 |
| `euclidean_cluster_drop_cloud.yml` | PCD replay with one cloud frame missing | negative scenario: `object_sink` must fail |
| `euclidean_cluster.yml` | real radar (wire your driver's `pointcloud`) | on-robot dataflow |

`dora run` from this directory (there is no `hub:` reference yet — the node is a CMake
build, not a pip/cargo package):

```bash
dora run dataflow/euclidean_cluster_s2.yml
cat dataflow/sink_output/s2/objects.jsonl
```

`pointcloud_replay` replaces a real lidar with an offline cloud file
(`.pcd` ascii/binary, `.bin` XYZI frame, or whitespace-separated `x y z [intensity]` text),
publishing `loops` copies at `rate_hz` with timestamps 0.1 s apart.

## Build

Requires CMake ≥ 3.16, a C++17 compiler, `nlohmann_json` ≥ 3.2, and the **dora C node
API** (`include/node_api.h` + `lib/libdora_node_api_c.a`, or `dora_node_api_c.lib` on
Windows). The SDK is the only build-time dependency that is not in a distro repo:

```bash
# dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz from dora-rs/dora releases
mkdir -p third_party/dora
tar xf dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz -C third_party/dora --strip-components=1

sudo apt install -y build-essential cmake nlohmann-json3-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Targets: `euclidean_cluster_node` (the node), `pointcloud_replay` (offline lidar source),
`object_sink` (JSON sink + in-dataflow expectations). `-DDORA_ROOT=<dir>` points at the SDK
elsewhere; the build fails with instructions when it is missing.

## Tests

The acceptance path is dora itself — no offline harness. [`tests/run_dora.sh`](tests/run_dora.sh)
(Windows: [`tests/run_dora.ps1`](tests/run_dora.ps1)) builds the node, runs the three
replay dataflows and checks that `object_sink` printed `RESULT: PASS` and that
`dataflow/sink_output/<s>/objects.jsonl` has one line per frame. It then runs
`euclidean_cluster_drop_cloud.yml`, which replays one cloud frame less than the sink
expects, and requires the sink to fail on `cloud frames`:

```bash
DORA_ROOT=/path/to/dora-sdk ./tests/run_dora.sh
```

Scenario data, expected values and the recorded run are in [`tests/`](tests/README.md).
`-DBUILD_DEV_TESTS=ON` additionally builds the core-library unit tests under `unit-tests/`;
they are a developer convenience and **not** part of acceptance (default off).

`.ci-skip` keeps this directory out of the `node_hub_test.sh` matrix: the driver only
provisions uv/cargo environments and cannot supply the dora C SDK. CI for this node lives
in [`.github/workflows/cmake-node-ci.yml`](../../.github/workflows/cmake-node-ci.yml), which
builds the core plus dev tests (`-DBUILD_DORA_NODE=OFF -DBUILD_DEV_TESTS=ON`), runs
`ctest`, and validates `dora-node.yml` with `dora validate --node-manifest`.

## Porting notes

| Item | Upstream | Here | Why |
| --- | --- | --- | --- |
| ROS / PCL / OpenCV | `ros`, `sensor_msgs`, `pcl_conversions`, `cv::Mat` | none, C++17 standard library only | dora nodes talk plain topics; the libraries were used for point types and `cvRound`/`cvCeil` only |
| Point cloud | `seq + stamp + 4×float` | `timestamp + count + 4×float` | matches the dora-nav driver layout |
| Colored output | `rgb_pointcloud` with `rand()` colours | `clustered_pointcloud` with the cluster index in `w` | reproducible output, no global random state |
| Cluster size limits | fixed 11 minimum, no maximum | configurable, defaults 11 / unlimited | keeps upstream behavior by default |
| `tracker`, `hungarian_bigraph_matcher`, `savetxt` | present but unused in the callback | not ported | dead code upstream |

The derivation is Apache-2.0 (Autoware), same as this repository.
