[English](README.md) | **简体中文**

# dora-euclidean-cluster

面向激光雷达点云的欧氏聚类与 Hough 主方向包围盒，移植自 Autoware 的
`perception/euclidean_cluster`，改造成独立的 dora 节点。

## 行为（Behavior）

两个阶段，逐行移植自原始节点（算法未改动）：

1. **极坐标栅格聚类**（`src/polar_grid_cluster.cpp`）——按极坐标栅格分箱
   （`polar_angle_deg` = 1°、`polar_range_size` = 0.25 m），超过 `max_range`（50 m）
   或高于 `max_z_height`（0.7 m）的点被丢弃，然后在栅格上做 4 邻域连通域标记
   （方位角轴首尾相接）。点数少于 `min_cluster_points`（默认 11，即原始硬编码常量）
   或多于 `max_cluster_points`（默认 0 = 不限制）的簇被丢弃。
2. **Hough 主方向包围盒**（`src/bounding_box.cpp`）——每个簇按 0.1 m 栅格化，用 Hough
   投票估计主方向，在该旋转坐标系下量取范围，输出 8 个角点与 `lwh`。点数超过 600 的
   簇做抽稀；无主方向胜出时保留原始的 `idx_max = -1` 回退逻辑。

`src/pipeline.cpp` 按原始顺序应用原始后置过滤：俯视面积 > 30 m²、长宽比 > 4 且宽度
< 0.1 m、三边都 < 0.4 m、任一边 < 0.1 m。没有存活簇的帧不发布 `LidarRawObject`
（与上游一致），而 `clustered_pointcloud` 每帧都发布（可能为空）。

## 输入（Inputs）

| 输入 | 类型 | 说明 |
| --- | --- | --- |
| `pointcloud` | 二进制、小端：`double timestamp` + `uint32 point_count` + `point_count × (float x, y, z, w)` | 单位为米的激光雷达帧；`w` 承载 intensity（聚类不使用）。布局与 dora-nav 驱动 / `pointcloud_transform` 一致。 |

## 输出（Outputs）

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `LidarRawObject` | UTF-8 JSON（`version: "1.0.0"`） | `{version, header{frame_id, timestamp}, objs[{bbox_point{x[],y[],z[]}, lwh{x,y,z}, x_pos, y_pos, z_pos}]}`。没有存活簇时不发布。 |
| `clustered_pointcloud` | 与输入相同的二进制布局 | 存活簇的全部点；`w` 是簇编号（从 0 开始），下游可按标签着色。每帧都发布。 |

坐标与单位跟随输入坐标系（`lidar`：x 前、y 左、z 上）；节点不做任何坐标变换。
长度单位为米，时间单位为 Unix epoch 秒，内部主方向单位为弧度。完整契约见
[`docs/interface.md`](docs/interface.md)。

### 消息边界（#113 / #114）

dora 1.x 节点之间传 Arrow IPC，但本节点两条主题仍按原始字节 / UTF-8 文本收发
（见 `docs/interface.md` 第 3、5 节），因此 `dora-node.yml` 刻意不写 `type`：1.1/1.2 的
注册类型表里没有 pointcloud / JSON 类型，自造一个会导致 `dora validate --node-manifest`
失败。**#113** 引入的 Arrow struct 内存布局与本节点不同，把它的缓冲直接交给本节点会按
错误 offset 解码；兼容输入或适配器在 **#114** 中协调。本节点不改协议，回放 dataflow 与
`object_sink` 仍是验收路径。

## 环境变量（Environment variables）

无。所有阈值来自通过 `args[1]` 传入的 JSON 配置
（[`config/euclidean_cluster.json`](config/euclidean_cluster.json)）：

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `frame_id` | `lidar` | JSON 输出的 `header.frame_id` |
| `polar_angle_deg` | `1.0` | 方位角分箱大小（度） |
| `polar_range_size` | `0.25` | 径向上分箱大小（米） |
| `max_range` | `50.0` | 超过该半径的点被丢弃 |
| `max_z_height` | `0.7` | 高于该高度的点被丢弃 |
| `min_cluster_points` | `11` | 最小簇点数（上游常量） |
| `max_cluster_points` | `0` | 最大簇点数，`0` = 不限制（上游行为） |

## 用法（Usage）

先构建（见 [构建](#构建build)），再接上构建出的可执行文件：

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

可直接运行的 dataflow 在 [`dataflow/`](dataflow)：

| dataflow | 输入 | 用途 |
| --- | --- | --- |
| `euclidean_cluster_s1.yml` | PCD 回放（单目标，5 m） | 验收场景 1 |
| `euclidean_cluster_s2.yml` | PCD 回放（6/14/25 m 三个目标） | 验收场景 2 |
| `euclidean_cluster_s3.yml` | PCD 回放（稀疏目标 + 过滤分支） | 验收场景 3 |
| `euclidean_cluster_drop_cloud.yml` | PCD 回放，少一帧云 | 负向场景：`object_sink` 必须失败 |
| `euclidean_cluster.yml` | 真实雷达（接你自己驱动的 `pointcloud`） | 实车数据流 |

在本目录下执行 `dora run`（目前没有 `hub:` 引用——本节点是 CMake 构建，不是
pip/cargo 包）：

```bash
dora run dataflow/euclidean_cluster_s2.yml
cat dataflow/sink_output/s2/objects.jsonl
```

`pointcloud_replay` 用离线点云文件替代真实激光雷达
（`.pcd` ascii/binary、`.bin` XYZI 帧，或空白分隔的 `x y z [intensity]` 文本），
按 `rate_hz` 发布 `loops` 份副本，时间戳间隔 0.1 s。

## 构建（Build）

需要 CMake ≥ 3.16、C++17 编译器、`nlohmann_json` ≥ 3.2，以及 **dora C node API**
（`include/node_api.h` + `lib/libdora_node_api_c.a`，Windows 上为
`dora_node_api_c.lib`）。SDK 是唯一不在发行版软件源里的构建依赖：

```bash
# dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz from dora-rs/dora releases
mkdir -p third_party/dora
tar xf dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz -C third_party/dora --strip-components=1

sudo apt install -y build-essential cmake nlohmann-json3-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

构建目标：`euclidean_cluster_node`（节点本体）、`pointcloud_replay`（离线雷达源）、
`object_sink`（JSON 输出汇 + 数据流内期望值校验）。`-DDORA_ROOT=<dir>` 用于指向别处的
SDK；缺失时构建失败并打印获取说明。

## 测试（Tests）

验收路径就是 dora 本身——没有离线测试工具。[`tests/run_dora.sh`](tests/run_dora.sh)
（Windows：[`tests/run_dora.ps1`](tests/run_dora.ps1)）会构建节点、跑 3 个回放 dataflow，
并检查 `object_sink` 打印了 `RESULT: PASS`，以及
`dataflow/sink_output/<s>/objects.jsonl` 每帧一行；随后再跑
`euclidean_cluster_drop_cloud.yml`（比 sink 期望少一帧云），要求 sink 在
`cloud frames` 这一项上报 FAIL：

```bash
DORA_ROOT=/path/to/dora-sdk ./tests/run_dora.sh
```

场景数据、期望值与运行记录见 [`tests/`](tests/README.md)。
`-DBUILD_DEV_TESTS=ON` 会额外构建 `unit-tests/` 下的核心库单测；它们只是开发便利，
**不**属于验收（默认关闭）。

`.ci-skip` 把本目录排除在 `node_hub_test.sh` 矩阵之外：该驱动只准备 uv/cargo 环境，
无法提供 dora C SDK。本节点的 CI 在
[`.github/workflows/cmake-node-ci.yml`](../../.github/workflows/cmake-node-ci.yml)：
构建核心库 + 开发单测（`-DBUILD_DORA_NODE=OFF -DBUILD_DEV_TESTS=ON`）、跑 `ctest`、
并用 `dora validate --node-manifest` 校验 `dora-node.yml`。

## 移植说明（Porting notes）

| 项目 | 上游 | 本节点 | 原因 |
| --- | --- | --- | --- |
| ROS / PCL / OpenCV | `ros`、`sensor_msgs`、`pcl_conversions`、`cv::Mat` | 都不使用，仅 C++17 标准库 | dora 节点只通过普通 topic 通信；这些库仅用于点类型与 `cvRound`/`cvCeil` |
| 点云格式 | `seq + stamp + 4×float` | `timestamp + count + 4×float` | 与 dora-nav 驱动布局一致 |
| 彩色输出 | `rgb_pointcloud`，用 `rand()` 取色 | `clustered_pointcloud`，`w` 为簇编号 | 输出可复现，无全局随机状态 |
| 簇点数限制 | 固定下限 11，无上限 | 可配置，默认 11 / 不限制 | 默认保持上游行为 |
| `tracker`、`hungarian_bigraph_matcher`、`savetxt` | 存在但回调中未使用 | 未移植 | 上游死代码 |

代码源自 Apache-2.0（Autoware），与本仓库一致。
