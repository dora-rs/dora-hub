[English](README.md) | **简体中文**

# dora-obstacle-bbox（O-10 障碍物包围盒）

为每个点簇估计有向包围盒与朝向，输出标准障碍物列表，供 DWA 与规划场景直接订阅。
输入就是 [`dora-euclidean-cluster`](../dora-euclidean-cluster) 的 `clustered_pointcloud`，
不需要适配节点。

```
clustered_pointcloud（二进制，第 4 个 float = 簇编号）
        │
        ▼
  obstacle_bbox  ──►  ObstacleList（JSON，schema 1.0.0）
                 └─►  obstacle_bbox_info（JSON，计数与时延）
```

## 算法

1. **分组**：按第 4 个 float 的簇编号归组。坐标/编号非有限、编号为负或 > 1,000,000、
   水平距离 > `max_range` 的点丢弃（超距丢点还会把该簇标成 `truncated`）。
2. **有向包围盒**：XY 协方差主方向（PCA，与 Open3D `get_oriented_bounding_box` 一致）
   作为初值；候选朝向取凸包各条边的方向（最小外接矩形必有一条边与凸包边共线），再以
   0.05° 细化。单帧只看到一个或两个立面时，簇的凸包近似直角三角形，三个贴边朝向的
   最小外接矩形**面积完全相同**——此时用"短边最长"裁决，选出真正贴住两个立面的矩形。
3. **过滤**：点数 < `min_cluster_points`、或任一边超出 `[min_* .. max_*]` 的簇丢弃。
4. **质量标识**：每个障碍物带 `point_count`、`fill_ratio`、`score`、`status`、`flags`
   （`sparse` / `truncated` / `degenerate_yaw` / `thin`）。
5. **发布**：`ObstacleList` **每帧都发布**（允许空列表），下游才能区分"没有障碍"与
   "上游没数据"（上游 `LidarRawObject` 在空帧时不发布，本节点刻意不同）。

簇编号不重排：`id` 为 `"obstacle_<cluster_id>"`，`cluster_id` 就是输入簇编号。

## 输入

| 输入 | 类型 | 说明 |
| --- | --- | --- |
| `clustered_pointcloud` | 小端二进制：`double timestamp` + `uint32 point_count` + `point_count × (float x, y, z, w)` | 单位米；`w` 为 0 起簇编号。与 `dora-euclidean-cluster` 的 `clustered_pointcloud` 逐字节一致（已用它的 `decodeXyzi()` 交叉核验，见 `pilot-1/tests/run-log.md`）。 |

## 输出

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `ObstacleList` | UTF-8 JSON，schema `1.0.0` | `{version, schema, units, header{frame_id, timestamp}, count, obstacles[]}`；每个障碍物含 `id`、`cluster_id`、`shape`、`dimensions{l,w,h}`、`pose{frame_id, position, orientation, yaw}`、`footprint[4]`、`bbox_corners{x[8],y[8],z[8]}`、`centroid`、`radius`、`quality{...}` |
| `obstacle_bbox_info` | UTF-8 JSON | 每帧计数（输入点/簇/障碍物/过滤与 flag 计数）与 `obb_ms`、`total_ms` |

坐标系与输入一致（默认 `lidar`：x 前 / y 左 / z 上），节点不做坐标变换；长度单位米，
时间单位 Unix epoch 秒，`pose.yaw` 为弧度、值域 `[-pi/2, pi/2)`（长边优先，所以
`dimensions.x >= dimensions.y`），姿态为只绕 z 的单位四元数。完整契约见
[docs/interface.md](docs/interface.md)。

### DWA 与 dora-moveit2 订阅

- **DWA**：`footprint`（4 个底面角点，米）直接作多边形障碍，`radius`（半对角线）作圆形
  膨胀半径，`cluster_id` 在帧内稳定、可作代价地图键。
- **dora-moveit2 规划场景**：与 `moveit_msgs/CollisionObject` 一一对应——`id` → `id`，
  `pose.position`/`pose.orientation` → `pose`，`shape: "box"` → `primitives[0].type = BOX`，
  `dimensions.x/y/z`（全长）→ `primitives[0].dimensions`。

验证边界：本环境只有 dora 1.2.0 与本工程，**没有** DWA 与 dora-moveit2 节点，映射已落地
并在数据流内做了结构断言，但**未与真实节点联调**，不能写成已验证。详见
[docs/interface.md](docs/interface.md) §5.4。

## 配置项（`config/obstacle_bbox.json`）

| 键 | 默认值 | 说明 |
| --- | --- | --- |
| `frame_id` | `lidar` | `header.frame_id` / `pose.frame_id` |
| `min_cluster_points` | `10` | 点数不足的簇丢弃 |
| `max_obstacles` | `128` | 每帧输出上限（按 `cluster_id` 升序） |
| `max_range` | `50.0` | 超过该水平距离的点丢弃（米） |
| `min_length` / `min_width` / `min_height` | `0.10` / `0.05` / `0.08` | 三边下限（米） |
| `max_length` / `max_width` / `max_height` | `12.0` / `6.0` / `4.0` | 三边上限（米） |
| `min_thickness` | `0.10` | 短边补厚下限（米），触发时打 `thin` |
| `full_points` | `40` | 达到该点数不再标 `sparse` |
| `voxel_size` | `0.2` | `fill_ratio` 的体素边长（米） |
| `truncated_range_margin` | `2.0` | 距 `max_range` 小于该余量即标 `truncated`（米） |

## 编译

需要 **dora C node API** 与 **nlohmann_json**（`>= 3.2`）。

```bash
# Linux：dora-libraries-c-x86_64-unknown-linux-gnu.tar.gz → third_party/dora（include/ + lib/）
sudo apt install -y build-essential cmake ninja-build nlohmann-json3-dev
pip install dora-rs-cli==1.2.0
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDORA_ROOT=/path/to/third_party/dora
cmake --build build --parallel
```

Windows 上官方只发布 MSVC 版 C 库：用 MSVC 直接链接，或用 MinGW + 本地 shim（见
`pilot-1/tests/run-log.md` 的“Windows / MinGW 上的链接差异”）。缺少 dora C API 或
nlohmann_json 时 CMake 直接失败并提示。

产物：`obstacle_bbox_node`（节点本体）、`cluster_replay`（离线点簇源）、
`obstacle_sink`（输出汇 + 数据流内断言）。

## 运行

```bash
# 1. 一条命令：构建 + 4 组场景 + 1 个负向场景
DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
# Windows
.\pilot-1\tests\run_dora.ps1 -DoraRoot E:\path\to\dora-sdk

# 2. 单场景
dora run dataflow/obstacle_bbox_s2.yml
cat dataflow/sink_output/s2/obstacle_list.jsonl

# 3. 与 euclidean_cluster 串联（参考编排，需要该节点先构建）
dora run dataflow/obstacle_bbox.yml
```

`dora run` 以数据流文件所在目录（`dataflow/`）为节点工作目录，yml 里的相对路径都相对
`dataflow/`。

### 离线点簇源

`cluster_replay <clusters.txt|clusters.bin> [rate_hz] [loops]`：文本每行 `x y z cluster`
（`#` 开头为注释），`.bin` 为二进制簇帧。默认 `rate_hz=10`、`loops=3`，时间戳从
`1735689600.0` 起每帧 +0.1 s。它输出的字节布局与 `dora-euclidean-cluster` 完全相同，
节点无法区分回放与真实上游。

## 测试

验收全部在 dora 上执行：4 组合成场景（单目标、多目标、稀疏+过滤、密集杂波含 thin/
degenerate）+ 1 个负向场景。sink 断言帧数、目标数、逐目标位置/尺寸/yaw/质量状态、过滤与
flag 计数、JSON 字段完整性、四元数归一、`footprint`/`bbox_corners` 与 `dimensions + pose`
的几何自洽，并打印 `RESULT: PASS|FAIL`。

```bash
DORA_ROOT=/path/to/dora-sdk ./pilot-1/tests/run_dora.sh
```

最近一次结果（Windows 11 / MSYS2 g++ 16.2.0 / Release），完整记录见
[pilot-1/tests/run-log.md](pilot-1/tests/run-log.md)：

| 场景 | 障碍物数 | `obb_ms` 平均 / 最大 | `total_ms` 平均 / 最大 |
| --- | ---: | ---: | ---: |
| s1 单目标（2232 点） | 1 | 0.318 / 0.378 | 0.342 / 0.402 |
| s2 多目标（4719 点） | 4 | 0.817 / 0.910 | 0.877 / 0.991 |
| s3 稀疏+过滤（5010 点） | 2 | 0.747 / 0.807 | 0.801 / 0.877 |
| s4 密集杂波（4102 点） | 4 | 0.570 / 0.578 | 0.611 / 0.619 |

三个正常观测场景的实测误差：位置 ≤ 0.003 m、尺寸 ≤ 0.002 m、yaw ≤ 0.05°。

## 已知限制 / 未验证

- **单面可见**：正对雷达、只露出一个立面的目标深度不可观测。节点仍输出盒体（短边补到
  `min_thickness`）并打 `thin`（`score` ×0.6）；多帧累积或传感器融合不在本节点范围。
- **近方形簇**：置 `degenerate_yaw`，朝向取覆盖该簇的最紧矩形，可能斜跨可见立面。
- **DWA / dora-moveit2**：字段映射已落地且在数据流内断言，未与真实消费者联调。
- **Linux**：工程无平台相关代码并提供 `run_dora.sh`，但已记录的实际运行只有 Windows。
- 时延为笔记本上单次运行、含 dora 进程间通信，只作量级参考。

## 目录结构

包本身就是一个标准 node-hub 节点（`CMakeLists.txt`、`dora-node.yml`、`src/`、`include/`、
`config/`、`dataflow/`、`docs/`、中英 README）。验收材料（测试驱动、场景数据、运行记录）都在
[`pilot-1/tests/`](pilot-1/tests/) 下，该目录之外就是可直接发布的节点。

`dataflow/obstacle_bbox_s{1,2,3,4}.yml` 与 `obstacle_bbox_negative.yml` 引用
`../pilot-1/tests/scenarios/`，属于测试数据流；`dataflow/obstacle_bbox.yml` 是可移植的
编排示例。`pilot-1/tests/logs/` 是运行输出，已忽略。

`node_hub_test.sh` 无法准备 dora C SDK 与 C++ 工具链，因此本节点带 `.ci-skip` 标记；CI 覆盖
在 `.github/workflows/cmake-node-ci.yml`（不依赖 SDK 构建核心库 + `dora validate`），回放场景
在本地跑。

## PR 信息

- 分支：`task/O-10-obstacle-bbox`
- PR 标题：`[O-10] Add obstacle-bbox`
- 目标仓库：`dora-rs/dora-hub`
- feature map 条目：<https://github.com/dorarobotics-dev/dora-hub/issues/26>
