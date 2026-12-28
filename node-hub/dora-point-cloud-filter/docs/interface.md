# 接口与数据格式

- 节点版本：`point_cloud_filter 1.0.0`（CMake `project(... VERSION 1.0.0)`）
- 统计 JSON schema：`1.0.0`（`filter_stats` 内的 `version` 字段）
- 点云二进制格式：`point_cloud_filter.pointcloud/1`（与 dora-nav 点云约定一致）

## 1. 节点与主题

| 方向 | 主题 | 类型 | 说明 |
| --- | --- | --- | --- |
| 输入 | `pointcloud` | 二进制点云 | 一帧 XYZI 点云（雷达坐标系） |
| 输出 | `filtered_pointcloud` | 二进制点云 | 滤波后的点云，**每帧都发布**（时域门控丢帧时为空帧） |
| 输出 | `filter_stats` | UTF-8 JSON | 每帧点数账目、逐阶段丢弃点数、累计值与时延，每帧一条 |

节点启动参数 `argv[1]` 为配置文件路径（dataflow 里通过 `args` 传入），默认
`../config/point_cloud_filter.json`。

**点数守恒约定**：任意一帧都满足

```
counts.input       = 输入帧点数
counts.kept        = filtered_pointcloud 的点数
counts.dropped     = input - kept
counts.dropped_by_stage[stage] = 该阶段丢掉的点数
sum(counts.dropped_by_stage) == counts.dropped
```

`filter_sink` 在数据流内逐帧校验这两条等式，`filtered_pointcloud` 的实际点数也必须
等于同一帧的 `counts.kept`。

### 离线雷达回放入口（`pointcloud_replay`）

`pointcloud_replay` 用离线点云文件替代真实雷达，作为 `pointcloud` 的输入源：

```bash
pointcloud_replay <cloud.pcd|cloud.xyz|cloud.txt|cloud.bin> [rate_hz] [loops]
```

| 输入 | 说明 |
| --- | --- |
| `.pcd` | PCD v0.7，`DATA ascii` 或 `DATA binary`；字段需包含 `x/y/z`（`TYPE F`、`SIZE 4`、`COUNT 1`），`intensity` 可选，缺失时置 0 |
| `.bin` | dora 点云二进制帧（见第 3 节，含 12 字节帧头） |
| 其它扩展名 | 文本点云，每行 `x y z [intensity]`（空白分隔，`#` 开头为注释） |

默认 `rate_hz=10`、`loops=3`；时间戳从 `1735689600.0` 起按 **1 / rate_hz** 递增。
因为时域门控只看消息时间戳，回放频率与时间戳步长一致才能让门控判定可复现。

## 2. 坐标系与单位

| 项目 | 约定 |
| --- | --- |
| 坐标系 | 与输入点云一致，默认 `lidar`：x 向前、y 向左、z 向上；节点**不做**坐标变换，输出点与输入点同一坐标系 |
| `frame_id` | 统计 JSON 的 `header.frame_id`，来自配置（默认 `lidar`），不改变坐标数值 |
| 长度 | 米（m）：点坐标、裁剪盒边界、体素叶大小、环形去离群的深度比与容差 |
| 时间 | 秒（s）：`timestamp` 为 Unix epoch 浮点秒，逐帧透传输入时间戳 |
| 频率 | 赫兹（Hz）：`temporal.max_rate_hz` |
| 时延 | 毫秒（ms）：`latency_ms.filter` / `latency_ms.processing` |
| 角度 | 度（°）：`ring_outlier` 的俯仰角范围/分辨率与方位角切段阈值；算法内部用弧度 |
| 点数 | 个（point）：所有 `counts.*` 与 `frame.index` 之外的整数字段 |

## 3. 二进制点云格式

小端序，无对齐填充、无 `frame_id` 字段：

```
offset 0   : double  timestamp    // Unix epoch 秒
offset 8   : uint32  point_count
offset 12  : point_count × 16 B   // 每个点 4 × float32
             float x, y, z, intensity
```

- 输入 `pointcloud`：`w` 为 intensity（反射强度），节点只把它当作不透明载荷。
- 输出 `filtered_pointcloud`：字段与输入逐点一致，`w` 仍是 intensity；
  - 裁剪 / 环形去离群 / 点数上限阶段逐点原样保留输入点（含 intensity）；
  - 体素降采样阶段输出体素质心，`intensity` 取体素内均值（与 PCL `VoxelGrid` 一致）。
- 合法性：`data_len == 12 + 16 × point_count` 且 `timestamp` 有限，否则整帧丢弃并打印错误
  （此时不发布任何帧，统计里也不会出现该帧）。
- 字节布局由 `point_cloud_filter::encodeXyzi()` / `decodeXyzi()` 实现，
  `pilot-1/tests/run_dora.sh` 里的 `filter_sink` 会逐帧解码并核对点数。

## 4. 滤波流水线

阶段顺序固定，每个阶段可单独开关；关掉的阶段不出现在 `stages` / `dropped_by_stage` 里。

| # | 阶段（`name`） | 维度 | 算法 | 上游蓝本 |
| ---: | --- | --- | --- | --- |
| 1 | `temporal` | 时域 | 帧级门控：与上一帧**被接受**的帧间隔 < 1/`max_rate_hz` 时整帧丢弃；时间戳回退或间隔 > `max_stamp_gap_s` 视为断流，重置计时 | 无（本节点新增，见第 7 节） |
| 2 | `crop_box` | 空域 | 轴对齐裁剪盒；`negative=false` 保留盒内点，`true` 保留盒外点；边界上的点两种模式都丢（与上游严格不等式一致） | `crop_box_point.cc` |
| 3 | `ring_outlier` | 空域 | 同环按方位角切段（方位角间隔或深度突变切段），段内点数 < `min_segment_points` 的整段丢弃；切段阈值必须大于雷达方位角步长 | `ring_outlier_filter.cc` |
| 4 | `voxel_grid` | 空域 | 体素降采样，每体素输出质心 | `voxel_grid_downsample_filter.cc`（PCL `VoxelGrid`） |
| 5 | `max_points` | 空域 | 点数超过上限时按等间隔抽稀（确定性，替代上游 `RandomSample`） | 同上（PCL `RandomSample` 的确定性替代） |

`temporal` 丢帧时后续阶段不执行，`stages` 里只有 `temporal` 一段（`in = 输入点数`、
`out = 0`），`filtered_pointcloud` 为空帧。因此“被丢弃的点数”始终可查：
`dropped_by_stage.temporal` 就是被门控丢掉的整帧点数之和。

## 5. `filter_stats` JSON

```json
{
  "version": "1.0.0",
  "header": {"frame_id": "lidar", "timestamp": 1735689600.0},
  "frame": {"index": 1, "accepted": true},
  "counts": {
    "input": 10381,
    "kept": 4264,
    "dropped": 6117,
    "dropped_by_stage": {"temporal": 0, "crop_box": 0, "ring_outlier": 588,
                          "voxel_grid": 5529, "max_points": 0},
    "stages": [
      {"name": "temporal", "in": 10381, "out": 10381, "dropped": 0},
      {"name": "crop_box", "in": 10381, "out": 10381, "dropped": 0},
      {"name": "ring_outlier", "in": 10381, "out": 9793, "dropped": 588},
      {"name": "voxel_grid", "in": 9793, "out": 4264, "dropped": 5529},
      {"name": "max_points", "in": 4264, "out": 4264, "dropped": 0}
    ]
  },
  "cumulative": {
    "frames": 1, "accepted_frames": 1, "dropped_frames": 0,
    "input": 10381, "kept": 4264, "dropped": 6117,
    "dropped_by_stage": {"temporal": 0, "crop_box": 0, "ring_outlier": 588,
                          "voxel_grid": 5529, "max_points": 0}
  },
  "latency_ms": {"filter": 1.4165, "processing": 4.5355}
}
```

| 字段 | 类型 | 单位 | 说明 |
| --- | --- | --- | --- |
| `version` | string | - | 统计 schema 版本，当前 `1.0.0` |
| `header.frame_id` | string | - | 坐标系名，来自配置（默认 `lidar`） |
| `header.timestamp` | number | s | 输入帧时间戳（Unix epoch 秒） |
| `frame.index` | int | - | 帧序号，节点启动以来从 1 递增（被丢弃的帧同样占号） |
| `frame.accepted` | bool | - | 时域门控是否放行本帧 |
| `counts.input` | int | point | 输入帧点数 |
| `counts.kept` | int | point | 输出点数 = `filtered_pointcloud` 点数 |
| `counts.dropped` | int | point | `input - kept` |
| `counts.dropped_by_stage` | object | point | 每个阶段的丢弃点数（仅出现在已执行的阶段） |
| `counts.stages` | array | point | 每个阶段的 `in` / `out` / `dropped` |
| `cumulative.*` | - | - | 节点启动以来的累计账目（同上语义），供在线监控 |
| `latency_ms.filter` | number | ms | 滤波流水线耗时（不含解码与编码） |
| `latency_ms.processing` | number | ms | 本帧端到端耗时：解码 + 滤波 + 编码 |

## 6. 配置项

配置文件为 JSON，缺省键取下面的默认值；`config/point_cloud_filter.json` 是推荐默认值
（裁剪盒 ±50 m / -3~5 m、体素 0.5×0.5×0.2 m、点数上限 5000，均来自上游）。

| 键 | 默认值 | 单位 | 说明 |
| --- | --- | --- | --- |
| `frame_id` | `lidar` | - | 统计 JSON 的坐标系名 |
| `temporal.enabled` | `true` | - | 时域门控开关 |
| `temporal.max_rate_hz` | `0.0` | Hz | 输出频率上限；`0` = 不限速（仅做单调性/断流检测） |
| `temporal.max_stamp_gap_s` | `0.5` | s | 断流阈值；相邻被接受帧间隔超过该值视为新序列，重置计时 |
| `crop_box.enabled` | `true` | - | 裁剪开关 |
| `crop_box.min_x/min_y/min_z` | `-50/-50/-3` | m | 裁剪盒下界 |
| `crop_box.max_x/max_y/max_z` | `50/50/5` | m | 裁剪盒上界 |
| `crop_box.negative` | `false` | - | `true` 时保留盒外点（上游 `negative` 语义） |
| `ring_outlier.enabled` | `true` | - | 环形去离群开关 |
| `ring_outlier.elevation_min_deg` | `-25.0` | ° | 环覆盖的俯仰角下界 |
| `ring_outlier.elevation_max_deg` | `15.0` | ° | 环覆盖的俯仰角上界（左闭右开） |
| `ring_outlier.elevation_resolution_deg` | `0.4` | ° | 环间隔；`环号 = (俯仰角 - min) / 该值` |
| `ring_outlier.max_rings` | `128` | 个 | 环数上限（与上游 `inputRingMap(128)` 一致） |
| `ring_outlier.azimuth_gap_deg` | `1.0` | ° | 相邻点方位角间隔超过该值即切段（上游 100，单位 0.01°）。**必须大于雷达的方位角步长**，否则每个点都自成一段、整帧被丢弃 |
| `ring_outlier.distance_ratio` | `1.1` | - | 相邻点深度比值超过该值即切段（上游 25.5） |
| `ring_outlier.depth_criterion` | `range` | - | `range` = 用径向距离比值；`z` = 复刻上游的 z 比值判据 |
| `ring_outlier.min_segment_points` | `2` | point | 段内点数下限，不足即整段丢弃（上游 `num_points_threshold=1` → `> 1`） |
| `voxel_grid.enabled` | `true` | - | 降采样开关 |
| `voxel_grid.leaf_size_x/y/z` | `0.5/0.5/0.2` | m | 体素叶大小（上游 `setLeafSize(0.5, 0.5, 0.2)`） |
| `max_points.enabled` | `true` | - | 点数上限开关 |
| `max_points.max_points` | `5000` | point | 点数上限（上游 `randomFilter(..., 5000)`） |

非法配置（`min >= max`、叶大小为 0、`max_rate_hz < 0`、`depth_criterion` 取值错误等）
会在启动时以可读原因退出，不会带着错误参数运行。

## 7. 与上游实现的差异

| 项目 | 上游（autoware pointcloud_preprocessor） | 本节点 | 原因 |
| --- | --- | --- | --- |
| 依赖 | ROS 2 + PCL + Eigen | C++17 标准库 | dora 节点不引入 ROS/PCL |
| 点云格式 | `sensor_msgs/PointCloud2` | `timestamp + count + 4×float` | 与 dora-nav 驱动一致 |
| 环号 / 方位角 | 点云自带的 `ring` / `azimuth` 通道 | 由 xyz 反推（俯仰角量化 / `atan2(y, x)`） | XYZI 帧没有这两个通道 |
| 深度切段判据 | `max(z1,z2) >= min(z1,z2) * ratio` | 默认 `range`（径向距离比值），可切回 `z` | z 同为负时上游判据恒成立，会把地面点切成单点段全部丢弃 |
| 点数上限 | PCL `RandomSample`（随机，不可复现） | 等间隔抽稀（确定性） | 同一输入必须得到同一输出，测试才可复现 |
| 参数 | 硬编码在 `main()` 里 | JSON 配置 | 验收要求“参数可配置” |
| 时域滤波 | 无 | `temporal` 帧级门控 | 任务要求“时域与空域滤波” |
| 丢点统计 | 只打印 `input/output size` | `filter_stats` 逐阶段计数 | 验收要求“被丢弃的点计数可查” |

## 8. 与 dora Arrow 消息的边界

dora 1.x 节点之间传的是 Arrow IPC。本节点的 `pointcloud` / `filtered_pointcloud` 按第 3 节的
原始字节收发，`filter_stats` 按 UTF-8 JSON 文本收发，都不使用 Arrow struct。因此
`dora-node.yml` 里刻意不写 `type`：1.1 / 1.2 的注册类型表里没有 pointcloud / JSON 类型，
写了会直接导致 `dora validate --node-manifest` 报 unknown type。代价是 dora 无法在拓扑层面
校验两端格式，这个约定只存在于本文档与 dataflow 的命名里。

跨节点的兼容性以 dataflow + `filter_sink` 的验收为准；编解码自身的往返由
`unit-tests/test_pointcloud_codec` 覆盖。

## 9. 版本策略

- 点云格式或统计 JSON 字段发生不兼容变化时，递增对应 `version` 并在 README 记录；
- 仅新增可选字段（JSON 键、配置键）时保持主版本不变；
- 节点版本随 CMake `project(VERSION ...)` 发布；`docs/interface.md` 与
  `config/point_cloud_filter.json` 的默认值必须与 `FilterConfig` 保持一致。
