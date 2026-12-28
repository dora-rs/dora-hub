**English** | [简体中文](README.zh-CN.md)

# dora-point-cloud-filter

Time- and space-domain filtering for lidar point clouds in dora: a frame-rate gate, a crop
box, ring outlier removal, voxel downsampling and a point cap — each stage configurable and
each stage's dropped-point count reported per frame.

Rewritten in C++17 from Autoware's `localization/pointcloud_preprocessor` dora nodes
(`crop_box_point`, `ring_outlier_filter`, `voxel_grid_downsample_filter`) without pulling in
ROS, PCL or Eigen. The time-domain stage and the per-stage drop accounting are new (the
blueprint has neither).

## Behavior

Five stages, fixed order, each switchable in the JSON config. A frame always satisfies
`input - kept == sum(dropped per stage)`, and `kept` equals the point count of the published
`filtered_pointcloud`.

| # | Stage | Domain | What it does | Upstream blueprint |
| ---: | --- | --- | --- | --- |
| 1 | `temporal` | time | Drops a whole frame when it arrives less than `1/max_rate_hz` seconds after the last **accepted** frame; a timestamp regression or a gap above `max_stamp_gap_s` restarts the timer | none (new) |
| 2 | `crop_box` | space | Axis-aligned box; keeps points inside, or outside when `negative` is true. Boundary points are dropped in both modes (upstream strict inequalities) | `crop_box_point.cc` |
| 3 | `ring_outlier` | space | Splits each ring into segments at azimuth gaps or depth jumps, then drops segments shorter than `min_segment_points` | `ring_outlier_filter.cc` |
| 4 | `voxel_grid` | space | One centroid per voxel | PCL `VoxelGrid` as used upstream |
| 5 | `max_points` | space | Deterministic even-stride decimation above a point cap | `RandomSample(..., 5000)` upstream |

A frame dropped by `temporal` skips the remaining stages, publishes an empty
`filtered_pointcloud` and reports only the `temporal` stage (`in` = frame size, `out` = 0),
so the dropped points stay accounted for.

Ring index and azimuth are reconstructed from xyz (quantized elevation angle and
`atan2(y, x)`) because dora's XYZI frame carries no `ring`/`azimuth` channel. See
[`docs/interface.md`](docs/interface.md) §7 for every deviation from upstream and why.

## Inputs

| Input | Type | Description |
| --- | --- | --- |
| `pointcloud` | binary, little-endian: `double timestamp` + `uint32 point_count` + `point_count × (float x, y, z, intensity)` | Lidar frame in meters, same layout as the dora-nav driver. `intensity` is treated as an opaque payload |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `filtered_pointcloud` | same binary layout as the input | Published every frame (empty when the temporal gate drops the frame). Intensity is passed through, except after `voxel_grid` where it is the voxel mean (PCL behaviour) |
| `filter_stats` | UTF-8 JSON (`version: "1.0.0"`) | `{version, header{frame_id, timestamp}, frame{index, accepted}, counts{input, kept, dropped, dropped_by_stage, stages[]}, cumulative{...}, latency_ms{filter, processing}}` |

Coordinates and units follow the input frame (`lidar`: x forward, y left, z up); the node does
no transforms. Lengths are meters, time is Unix epoch seconds, angles in the config are
degrees, latencies are milliseconds. The full contract is in
[`docs/interface.md`](docs/interface.md).

## Configuration

All parameters come from the JSON file passed as `args[1]`
([`config/point_cloud_filter.json`](config/point_cloud_filter.json)); there are no
environment variables. Defaults are the upstream values:

| Key | Default | Meaning |
| --- | --- | --- |
| `frame_id` | `lidar` | `header.frame_id` of the stats JSON |
| `temporal.enabled` / `max_rate_hz` / `max_stamp_gap_s` | `true` / `0` / `0.5` | Frame gate; `max_rate_hz = 0` disables rate limiting (monotonic/gap checks stay on) |
| `crop_box.enabled` / `min_x..max_z` / `negative` | `true` / `-50,-50,-3 .. 50,50,5` / `false` | Axis-aligned crop in meters |
| `ring_outlier.enabled` / `elevation_min_deg` / `elevation_max_deg` / `elevation_resolution_deg` / `max_rings` | `true` / `-25` / `15` / `0.4` / `128` | Ring geometry reconstructed from elevation |
| `ring_outlier.azimuth_gap_deg` / `distance_ratio` / `depth_criterion` / `min_segment_points` | `1.0` / `1.1` / `range` / `2` | Segment splitting and the minimum segment size |
| `voxel_grid.enabled` / `leaf_size_x` / `leaf_size_y` / `leaf_size_z` | `true` / `0.5` / `0.5` / `0.2` | Voxel leaf size in meters |
| `max_points.enabled` / `max_points` | `true` / `5000` | Point cap per frame |

Invalid values (`min >= max`, zero leaf size, negative rate, unknown `depth_criterion`) fail
at startup with a readable reason.

## Usage

Build first (see [Build](#build)), then wire the built executables:

```yaml
nodes:
  - id: lidar_replay                       # or your real lidar driver
    path: ../build/pointcloud_replay
    args: ../pilot-1/tests/scenarios/scenario_01_urban_near.pcd 10 5
    outputs:
      - pointcloud
  - id: point_cloud_filter
    path: ../build/point_cloud_filter_node
    args: ../config/point_cloud_filter.json
    inputs:
      pointcloud: lidar_replay/pointcloud
    outputs:
      - filtered_pointcloud
      - filter_stats
  - id: filter_sink
    path: ../build/filter_sink
    args: sink_output/s1 --scenario ../pilot-1/tests/scenarios/scenario_01_urban_near.pcd --truth ../pilot-1/tests/scenarios/scenario_01_urban_near_truth.json --expect-frames 5 --min-retention 0.90
    inputs:
      filtered_pointcloud: point_cloud_filter/filtered_pointcloud
      filter_stats: point_cloud_filter/filter_stats
```

Ready-to-run dataflows live in [`dataflow/`](dataflow):

| Dataflow | Input | Purpose |
| --- | --- | --- |
| `point_cloud_filter_s1.yml` | PCD replay, near urban scene | default chain: crop + outlier + downsample + cap |
| `point_cloud_filter_s2.yml` | PCD replay with 62/88 m towers | tighter crop box: out-of-box structures must disappear |
| `point_cloud_filter_s3.yml` | PCD replay at 40 Hz | time-domain gate: 30 of 60 frames accepted |
| `point_cloud_filter_s4.yml` | PCD replay at 40 Hz, 20k points | throughput (≥ 30 Hz output) and latency |
| `point_cloud_filter_s5.yml` | PCD replay, 20.7 % noise | outlier removal on a noise-heavy scene |
| `point_cloud_filter_drop_cloud.yml` | PCD replay with one frame missing | negative scenario: `filter_sink` must fail |
| `point_cloud_filter.yml` | real lidar driver | on-robot dataflow |

```bash
dora run dataflow/point_cloud_filter_s4.yml
cat dataflow/sink_output/s4/summary.json
```

`pointcloud_replay` replaces a real lidar with an offline cloud file (`.pcd` ascii/binary,
`.bin` XYZI frame, or whitespace-separated `x y z [intensity]` text), publishing `loops`
copies at `rate_hz` with timestamps `1/rate_hz` apart — so the time-domain gate sees exactly
the configured frame interval.

## Build

Requires CMake ≥ 3.16, a C++17 compiler, `nlohmann_json` ≥ 3.2, and the **dora C node API**
(`include/node_api.h` + `lib/libdora_node_api_c.a`, or `dora_node_api_c.lib` on Windows). The
SDK is the only build-time dependency that is not in a distro repo:

```bash
# dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz from dora-rs/dora releases
mkdir -p third_party/dora
tar xf dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz -C third_party/dora --strip-components=1

sudo apt install -y build-essential cmake nlohmann-json3-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Targets: `point_cloud_filter_node` (the node), `pointcloud_replay` (offline lidar source),
`filter_sink` (stats sink + in-dataflow assertions). `-DDORA_ROOT=<dir>` points at the SDK
elsewhere; the build fails with instructions when it is missing.

## Tests

The acceptance path is dora itself — no offline harness. [`pilot-1/tests/run_dora.sh`](pilot-1/tests/run_dora.sh)
(Windows: [`pilot-1/tests/run_dora.ps1`](pilot-1/tests/run_dora.ps1)) builds the node, runs the
five replay dataflows and requires `filter_sink` to print `RESULT: PASS` in each, then runs
`point_cloud_filter_drop_cloud.yml` and requires the sink to fail on the frame count.

```bash
DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
```

`filter_sink` asserts, inside the data flow: frame counts, per-frame accounting
(`kept + dropped == input`, `sum(stages) == dropped`), published cloud size vs `kept`,
per-stage drop minimums, feature retention against the scenario ground truth, noise removal,
no leftovers of out-of-box structures, output rate and average processing latency.

Last recorded run (Windows 11, MSVC 19.51 / Visual Studio 18 2026, Release, dora-cli 1.2.0):

| Scenario | Frames | Retention | Noise kept | Output rate | `processing_ms` avg | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| s1 near urban | 5 | 1.000 | 3.2 % | 9.13 Hz | 2.69 | PASS |
| s2 out of box | 5 | 1.000 | 2.0 % | 9.31 Hz | 2.90 | PASS |
| s3 temporal gate | 60 (30 accepted) | 1.000 | 3.2 % | 33.80 Hz | 1.07 | PASS |
| s4 throughput, 20k points | 60 | 0.9997 | 3.1 % | 31.95 Hz | 3.42 | PASS |
| s5 noise-heavy | 5 | 1.000 | 5.9 % | 9.57 Hz | 2.17 | PASS |
| drop-cloud (negative) | 2 (expected 3) | - | - | - | - | FAIL as designed |

Scenario data, expected values and the full record are in [`pilot-1/tests/`](pilot-1/tests/README.md).
`-DBUILD_DEV_TESTS=ON` additionally builds the core-library unit tests under `unit-tests/`;
they are a developer convenience and **not** part of acceptance (default off).

## Porting notes

| Item | Upstream | Here | Why |
| --- | --- | --- | --- |
| ROS / PCL / Eigen | `rclcpp`, `sensor_msgs`, `pcl::VoxelGrid`, `Eigen::Vector4f` | none, C++17 standard library | dora nodes talk plain topics; PCL was used for voxel grid and random sampling only |
| Ring / azimuth | per-point channels | reconstructed from xyz | the dora XYZI frame has neither |
| Depth split criterion | `max(z1,z2) >= min(z1,z2) * ratio` | `range` (radial ratio) by default, `z` selectable | with negative z the upstream test always fires and shreds the ground into single-point segments |
| Point cap | `RandomSample` (RNG) | deterministic even stride | reproducible acceptance runs |
| Parameters | hard-coded in `main()` | JSON config | configurability is an acceptance criterion |
| Drop statistics | `std::cout` sizes only | `filter_stats` per-stage counts | "dropped points must be inspectable" |
| Time domain | absent | `temporal` frame gate | the task asks for time- and space-domain filtering |

The derivation is Apache-2.0 (Autoware), same as this repository.
