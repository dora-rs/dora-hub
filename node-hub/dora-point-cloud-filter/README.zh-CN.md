[English](README.md) | **简体中文**

# dora-point-cloud-filter

dora 上的点云时域 + 空域滤波节点：帧率门控、裁剪盒、环形去离群、体素降采样与点数上限，
每个阶段都可配置，并且**每个阶段丢弃的点数都逐帧可查**。

以 Autoware `localization/pointcloud_preprocessor` 的三个 dora 滤波节点
（`crop_box_point`、`ring_outlier_fliter`、`voxel_grid_downsample_filtre`）为蓝本重写成
C++17 实现，不引入 ROS / PCL / Eigen。时域门控与逐阶段丢点统计是本节点新增的
（蓝本里没有）。

## 行为

五个阶段，顺序固定，每个都可在 JSON 配置里单独开关。任意一帧都满足
`input - kept == 各阶段 dropped 之和`，且 `kept` 等于发布的 `filtered_pointcloud` 点数。

| # | 阶段 | 维度 | 做的事 | 上游蓝本 |
| ---: | --- | --- | --- | --- |
| 1 | `temporal` | 时域 | 与上一帧**被接受**的帧间隔小于 `1/max_rate_hz` 秒时整帧丢弃；时间戳回退或间隔超过 `max_stamp_gap_s` 视为断流，重置计时 | 无（新增） |
| 2 | `crop_box` | 空域 | 轴对齐裁剪盒：默认保留盒内点，`negative` 为真时保留盒外点；边界上的点两种模式都丢（沿用上游严格不等式） | `crop_box_point.cc` |
| 3 | `ring_outlier` | 空域 | 同一激光环按方位角间隔或深度突变切段，段内点数不足 `min_segment_points` 的整段丢弃 | `ring_outlier_fliter.cc` |
| 4 | `voxel_grid` | 空域 | 每个体素输出一个质心 | 上游所用的 PCL `VoxelGrid` |
| 5 | `max_points` | 空域 | 点数超过上限时按等间隔抽稀（确定性） | 上游 `RandomSample(..., 5000)` |

`temporal` 丢帧时后续阶段不执行，发布空的 `filtered_pointcloud`，统计里只记 `temporal`
一段（`in` = 帧点数、`out` = 0），因此被丢的点依然可查。

环号与方位角由 xyz 反推（俯仰角量化 + `atan2(y, x)`），因为 dora 的 XYZI 帧没有
`ring` / `azimuth` 通道。与上游的每一处差异及原因见
[`docs/interface.md`](docs/interface.md) 第 7 节。

## 输入

| 输入 | 类型 | 说明 |
| --- | --- | --- |
| `pointcloud` | 二进制，小端：`double timestamp` + `uint32 point_count` + `point_count × (float x, y, z, intensity)` | 雷达坐标系点云，单位米；格式与 dora-nav 驱动一致，`intensity` 只作为不透明载荷透传 |

## 输出

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `filtered_pointcloud` | 与输入同格式的二进制点云 | **每帧都发布**（时域门控丢帧时为空帧）。intensity 逐点透传；经 `voxel_grid` 后为体素内均值（与 PCL 一致） |
| `filter_stats` | UTF-8 JSON（`version: "1.0.0"`） | `{version, header{frame_id, timestamp}, frame{index, accepted}, counts{input, kept, dropped, dropped_by_stage, stages[]}, cumulative{...}, latency_ms{filter, processing}}` |

坐标系与单位跟随输入（`lidar`：x 前、y 左、z 上），节点不做坐标变换。长度单位米，
时间单位 Unix epoch 秒，配置里的角度单位度，时延单位毫秒。完整约定见
[`docs/interface.md`](docs/interface.md)。

## 配置

所有参数来自 `args[1]` 传入的 JSON（[`config/point_cloud_filter.json`](config/point_cloud_filter.json)），
不使用环境变量。默认值为上游取值：

| 键 | 默认值 | 说明 |
| --- | --- | --- |
| `frame_id` | `lidar` | 统计 JSON 的 `header.frame_id` |
| `temporal.enabled` / `max_rate_hz` / `max_stamp_gap_s` | `true` / `0` / `0.5` | 帧级门控；`max_rate_hz = 0` 表示不限速（单调性/断流检测仍生效） |
| `crop_box.enabled` / `min_x..max_z` / `negative` | `true` / `-50,-50,-3 .. 50,50,5` / `false` | 米制轴对齐裁剪盒 |
| `ring_outlier.enabled` / `elevation_min_deg` / `elevation_max_deg` / `elevation_resolution_deg` / `max_rings` | `true` / `-25` / `15` / `0.4` / `128` | 由俯仰角反推的环几何 |
| `ring_outlier.azimuth_gap_deg` / `distance_ratio` / `depth_criterion` / `min_segment_points` | `1.0` / `1.1` / `range` / `2` | 切段判据与最小段长 |
| `voxel_grid.enabled` / `leaf_size_x` / `leaf_size_y` / `leaf_size_z` | `true` / `0.5` / `0.5` / `0.2` | 体素叶大小（米） |
| `max_points.enabled` / `max_points` | `true` / `5000` | 单帧点数上限 |

非法取值（`min >= max`、叶大小为 0、频率为负、`depth_criterion` 取值未知等）会在启动时
以可读原因退出。

## 使用

先构建（见[构建](#构建)），然后把可执行文件接进数据流：

```yaml
nodes:
  - id: lidar_replay                       # 或真实雷达驱动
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

可直接运行的数据流在 [`dataflow/`](dataflow)：

| 数据流 | 输入 | 用途 |
| --- | --- | --- |
| `point_cloud_filter_s1.yml` | 近距城区 PCD 回放 | 默认链：裁剪 + 去离群 + 降采样 + 点数上限 |
| `point_cloud_filter_s2.yml` | 含 62/88 m 高层的 PCD 回放 | 收紧裁剪盒：盒外结构必须全部消失 |
| `point_cloud_filter_s3.yml` | 40 Hz PCD 回放 | 时域门控：60 帧里放行 30 帧 |
| `point_cloud_filter_s4.yml` | 40 Hz、2 万点 PCD 回放 | 满帧吞吐（输出 ≥ 30 Hz）与时延 |
| `point_cloud_filter_s5.yml` | 噪点占 20.7% 的 PCD 回放 | 高噪点密度下的去离群能力 |
| `point_cloud_filter_drop_cloud.yml` | 少一帧的 PCD 回放 | 负向场景：`filter_sink` 必须失败 |
| `point_cloud_filter.yml` | 真实雷达驱动 | 上位机/整机数据流 |

```bash
dora run dataflow/point_cloud_filter_s4.yml
cat dataflow/sink_output/s4/summary.json
```

`pointcloud_replay` 用离线点云文件替代真实雷达（`.pcd` ascii/binary、`.bin` XYZI 帧，或
空白分隔的 `x y z [intensity]` 文本），按 `rate_hz` 重复发布 `loops` 帧，时间戳步长为
`1/rate_hz` —— 时域门控看到的帧间隔与配置完全一致，判定可复现。

## 构建

需要 CMake ≥ 3.16、C++17 编译器、`nlohmann_json` ≥ 3.2，以及 **dora C node API**
（`include/node_api.h` + `lib/libdora_node_api_c.a`，Windows 上是 `dora_node_api_c.lib`）。
SDK 是唯一不在发行版软件源里的构建依赖：

```bash
# dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz（dora-rs/dora releases）
mkdir -p third_party/dora
tar xf dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz -C third_party/dora --strip-components=1

sudo apt install -y build-essential cmake nlohmann-json3-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

产物：`point_cloud_filter_node`（节点）、`pointcloud_replay`（离线雷达源）、`filter_sink`
（统计汇 + 数据流内断言）。SDK 在别处时用 `-DDORA_ROOT=<dir>`；缺失时构建会直接失败
并给出获取方式。

## 测试

验收路径就是 dora 本身，没有离线脚本。[`pilot-1/tests/run_dora.sh`](pilot-1/tests/run_dora.sh)
（Windows 用 [`pilot-1/tests/run_dora.ps1`](pilot-1/tests/run_dora.ps1)）会构建节点、依次跑
5 组回放数据流并要求 `filter_sink` 打印 `RESULT: PASS`，最后跑
`point_cloud_filter_drop_cloud.yml` 并要求 sink 因帧数不足而失败。

```bash
DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
```

`filter_sink` 在数据流内断言：帧数、逐帧点数账目（`kept + dropped == input`、
`sum(stages) == dropped`）、发布点云点数与 `kept` 一致、各阶段丢点下限、按场景真值计算的
有效特征保留率、噪点去除比例、盒外结构零残留、输出频率与平均处理时延。

最近一次运行记录（Windows 11、MSVC 19.51 / Visual Studio 18 2026、Release、dora-cli 1.2.0）：

| 场景 | 帧数 | 保留率 | 噪点残留 | 输出频率 | `processing_ms` 均值 | 结果 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| s1 近距城区 | 5 | 1.000 | 3.2 % | 9.13 Hz | 2.69 | PASS |
| s2 盒外结构 | 5 | 1.000 | 2.0 % | 9.31 Hz | 2.90 | PASS |
| s3 时域门控 | 60（放行 30） | 1.000 | 3.2 % | 33.80 Hz | 1.07 | PASS |
| s4 满帧吞吐（2 万点） | 60 | 0.9997 | 3.1 % | 31.95 Hz | 3.42 | PASS |
| s5 高噪点密度 | 5 | 1.000 | 5.9 % | 9.57 Hz | 2.17 | PASS |
| drop-cloud（负向） | 2（期望 3） | - | - | - | - | 按设计 FAIL |

场景数据、期望值与完整运行记录在 [`pilot-1/tests/`](pilot-1/tests/README.md)。
`-DBUILD_DEV_TESTS=ON` 会额外构建 `unit-tests/` 下的核心库单元测试，属于开发自检，
**不属于**验收路径（默认关闭）。

## 移植说明

| 项目 | 上游 | 本节点 | 原因 |
| --- | --- | --- | --- |
| ROS / PCL / Eigen | `rclcpp`、`sensor_msgs`、`pcl::VoxelGrid`、`Eigen::Vector4f` | 无，仅 C++17 标准库 | dora 节点之间只传话题；PCL 只被用来做体素降采样与随机采样 |
| 环号 / 方位角 | 点云自带的通道 | 由 xyz 反推 | dora 的 XYZI 帧没有这两个通道 |
| 深度切段判据 | `max(z1,z2) >= min(z1,z2) * ratio` | 默认用径向距离比值，可切回 `z` | z 同为负时上游判据恒成立，会把地面切成单点段全部丢弃 |
| 点数上限 | `RandomSample`（随机） | 等间隔抽稀（确定性） | 同一输入必须得到同一输出，验收才可复现 |
| 参数 | 硬编码在 `main()` | JSON 配置 | “参数可配置”是验收要求 |
| 丢点统计 | 只打印 input/output 点数 | `filter_stats` 逐阶段计数 | “被丢弃的点计数可查”是验收要求 |
| 时域滤波 | 无 | `temporal` 帧级门控 | 任务要求时域 + 空域滤波 |

派生代码沿用 Autoware 的 Apache-2.0 许可，与本仓库一致。
