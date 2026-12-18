# 接口与数据格式

- 节点版本：`obstacle_bbox 1.0.0`（CMake `project(... VERSION 1.0.0)`）
- 目标 JSON schema：`dora_nav.obstacle_list` `1.0.0`
- 输入点簇二进制格式：与 `euclidean_cluster.pointcloud/1` 的 `clustered_pointcloud` 逐字节一致

## 1. 节点与主题

| 方向 | 主题 | 类型 | 说明 |
| --- | --- | --- | --- |
| 输入 | `clustered_pointcloud` | 二进制点簇 | `doubles timestamp + uint32 count + N x 4 x float`，第 4 个 float 为 0 起簇编号 |
| 输出 | `ObstacleList` | UTF-8 JSON | 障碍物列表，**每帧都发布**（允许空列表） |
| 输出 | `obstacle_bbox_info` | UTF-8 JSON | 每帧统计与时延（诊断用，下游可忽略） |

节点启动参数 `argv[1]` 为配置文件路径（默认 `../config/obstacle_bbox.json`），配置项见 §7。

输入格式是 `dora-euclidean-cluster` 的 `clustered_pointcloud` 输出：把
`euclidean_cluster/clustered_pointcloud` 直接接到本节点的 `clustered_pointcloud` 即可，
不需要适配节点。字节布局的一致性用 `euclidean_cluster::decodeXyzi()` 做过交叉核验，
结果见 `pilot-1/tests/run-log.md` 的“输入格式兼容性”。

### 与 `LidarRawObject`（euclidean_cluster 的输出）的关系

`LidarRawObject` 每个目标只有 8 个角点、`lwh` 与中心，没有坐标系/质量/单位声明，
也没有可直接做碰撞检查的形状语义。本节点的 `ObstacleList` 在同样的信息之上补齐了
坐标系、单位、位姿四元数、底面足迹、外接半径与质量标识，供 DWA / 规划场景直接使用。
两者可以并存（同时订阅），字段对照见 §5.3。

## 2. 坐标系与单位

| 项目 | 约定 |
| --- | --- |
| 坐标系 | 与输入点簇一致，默认 `lidar`：x 前、y 左、z 上；节点不做坐标变换 |
| `frame_id` | `header.frame_id` 与 `pose.frame_id`，来自配置（默认 `lidar`） |
| 长度 | 米（m）：点坐标、`dimensions`、`pose.position`、`footprint`、`bbox_corners`、`radius` |
| 时间 | 秒（s）：Unix epoch 浮点秒，逐帧透传输入时间戳 |
| 角度 | 弧度（rad）：`pose.yaw`（长边方向相对 +x，值域 `[-pi/2, pi/2)`）；四元数为无量纲单位四元数 |
| 体积类 | `fill_ratio` / `score` 为 0..1 无量纲 |

`sink_output/*/obstacle_list.jsonl` 里每行是一帧完整 JSON。

## 3. 输入：`clustered_pointcloud` 二进制格式

小端序，无对齐填充、无 `frame_id` 字段：

```
offset 0    : double  timestamp    // Unix epoch 秒
offset 8    : uint32  point_count
offset 12   : point_count x 16 B   // 每点 4 x float32
              float x, y, z, cluster
```

- `cluster` 为 0 起的簇编号（整数值用 float32 精确表示），不是 intensity；
- 合法性：`data_len == 12 + 16 x point_count`、`timestamp` 有限、`point_count <= 5,000,000`，
  否则整帧丢弃并打印错误（不发布 `ObstacleList`）；
- 逐点校验：坐标/簇编号非有限值、簇编号为负或 > 1,000,000 的点计入 `invalid_points` 后丢弃；
- 超过 `max_range` 的点按点丢弃并计入 `filtered_range_points`，该簇会被标记 `truncated`。

字节布局由 `obstacle_bbox::decodeClusterFrame()` / `encodeClusterFrame()` 实现
（`src/cluster_frame.cpp`），与 `euclidean_cluster::decodeXyzi()` / `encodeXyzi()` 同构。

## 4. 输出：`ObstacleList` JSON（schema 1.0.0）

```json
{
  "version": "1.0.0",
  "schema": "dora_nav.obstacle_list",
  "units": {"length": "m", "angle": "rad", "time": "s"},
  "header": {"frame_id": "lidar", "timestamp": 1735689600.0},
  "count": 1,
  "obstacles": [
    {
      "id": "obstacle_0",
      "cluster_id": 0,
      "shape": "box",
      "dimensions": {"x": 4.5, "y": 1.9, "z": 1.6},
      "pose": {
        "frame_id": "lidar",
        "position": {"x": 12.0, "y": 3.5, "z": 0.8},
        "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        "yaw": 0.0
      },
      "footprint": [
        {"x": 9.75, "y": 2.55}, {"x": 14.25, "y": 2.55},
        {"x": 14.25, "y": 4.45}, {"x": 9.75, "y": 4.45}
      ],
      "bbox_corners": {
        "x": [9.75, 14.25, 14.25, 9.75, 9.75, 14.25, 14.25, 9.75],
        "y": [2.55, 2.55, 4.45, 4.45, 2.55, 2.55, 4.45, 4.45],
        "z": [0.0, 0.0, 0.0, 0.0, 1.6, 1.6, 1.6, 1.6]
      },
      "centroid": {"x": 11.279, "y": 2.854, "z": 0.8},
      "radius": 2.4423,
      "quality": {
        "point_count": 2098,
        "fill_ratio": 0.139,
        "score": 1.0,
        "status": "valid",
        "flags": []
      }
    }
  ]
}
```

### 4.1 顶层字段

| 字段 | 类型 | 单位 | 说明 |
| --- | --- | --- | --- |
| `version` | string | - | schema 版本，当前 `1.0.0` |
| `schema` | string | - | 固定 `dora_nav.obstacle_list` |
| `units` | object | - | 固定 `{length: m, angle: rad, time: s}`，显式声明物理单位 |
| `header.frame_id` | string | - | 坐标系名，来自配置 |
| `header.timestamp` | number | s | 输入帧时间戳（Unix epoch 秒） |
| `count` | integer | - | `obstacles` 数组长度 |
| `obstacles` | array | - | 障碍物列表，可能为空 |

### 4.2 单个障碍物字段

| 字段 | 类型 | 单位 | 说明 |
| --- | --- | --- | --- |
| `id` | string | - | 稳定标识 `"obstacle_<cluster_id>"`，可直接用作 MoveIt 的 `CollisionObject.id` |
| `cluster_id` | integer | - | 输入点簇编号（不重排、不重新编号） |
| `shape` | string | - | 固定 `"box"` |
| `dimensions.x/y/z` | number | m | 盒体**全长**：`x` 为长边、`y` 为短边、`z` 为高（与 euclidean_cluster 的 `lwh` 同义） |
| `pose.frame_id` | string | - | 与 `header.frame_id` 相同 |
| `pose.position` | object | m | 盒体中心（`z` 为底面与顶面中点） |
| `pose.orientation` | object | - | 只绕 +z 的单位四元数：`{x: 0, y: 0, z: sin(yaw/2), w: cos(yaw/2)}` |
| `pose.yaw` | number | rad | 长边方向相对 +x 的偏航角，归一到 `[-pi/2, pi/2)`；与 `orientation` 一致（对 180° 等价） |
| `footprint` | array[4] | m | 底面 4 个角点（`x`, `y`），俯视逆时针；DWA 可直接用作膨胀多边形 |
| `bbox_corners` | object | m | 8 个角点，数组顺序 0-3 底面、4-7 顶面，与 `footprint` 一一对应 |
| `centroid` | object | m | 簇内点的算术平均（不是盒体中心；单面可见时二者不同） |
| `radius` | number | m | 底面半对角线 `0.5 x hypot(dimensions.x, dimensions.y)`，圆形膨胀半径 |
| `quality` | object | - | 质量标识，见 §4.3 |

### 4.3 `quality` 质量标识

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `point_count` | integer | 该簇参与估计的点数 |
| `fill_ratio` | number | 盒体被 0.2 m 体素占据的比例：`占据体素数 / 总体素数`。表面观测通常 0.05~0.4，实心感更强时更高；只作参考，默认不参与过滤 |
| `score` | number | 0..1 启发式置信度，公式见下 |
| `status` | string | `"valid"`（无任何 flag）或 `"degraded"`（至少一个 flag） |
| `flags` | array[string] | 见下表，可能为空 |

| flag | 触发条件 | 含义 / 下游建议 |
| --- | --- | --- |
| `sparse` | `point_count < full_points`（默认 40） | 点太稀，尺寸/朝向精度下降；远距目标常见 |
| `truncated` | 簇内最大水平距离 `>= max_range - truncated_range_margin`（默认 50-2 m），或该簇有点因超距被丢弃 | 目标被量程窗口截断，尺寸偏小 |
| `degenerate_yaw` | XY 协方差两个特征值之比 `<= 1.001` | XY 近似各向同性，朝向不可观测，盒体是覆盖该簇的紧致矩形 |
| `thin` | 估计短边 `< min_thickness`（默认 0.10 m）并被补到该值 | 只看到一个立面（正对雷达），厚度是补出来的，**深度不可信** |

`score` 的定义（不是概率，只是排序用的启发式）：

```
score = min(1, point_count / full_points)
        x (truncated ? 0.5 : 1)
        x (degenerate_yaw ? 0.7 : 1)
        x (thin ? 0.6 : 1)
```

### 4.4 朝向估计与已知几何限制

1. **PCA 初值**：对簇的 XY 坐标求 2x2 协方差，主方向作为初始 yaw（与 Open3D
   `get_oriented_bounding_box` 的做法一致）。
2. **凸包边候选**：最小外接矩形必有一条边与凸包某条边共线，因此候选朝向直接取凸包
   各边方向（精确解，不用角度网格），再用 ±1°/0.05° 局部细化。
3. **并列裁决**：单帧只看到一两个立面时，簇的凸包近似直角三角形，三个贴边朝向的最小
   外接矩形面积完全相同。因此在"面积不超过最小值 0.1%"的候选里取**短边最长**的那个：
   贴住两个立面的矩形成了并列里短边最长的解，斜切矩形短边明显更短。
4. **单面可见**：如果目标只露出一个立面（正对雷达），点在 XY 上近似共线，深度不可观测。
   节点仍会输出盒体（短边补到 `min_thickness`），并打 `thin` 标识 —— 这是单帧激光的
   固有歧义，不是实现缺陷；需要准确深度时应做多帧累积或传感器融合。
5. `dimensions.x >= dimensions.y`，`yaw` 对应长边；下游按 180° 周期处理朝向即可。

## 5. 下游订阅

### 5.1 DORA_NAV 的 DWA

DWA 需要"障碍物占据区域 + 膨胀半径"，本节点提供两种等价表达：

- `footprint`：底面 4 个角点（米），可直接作为多边形障碍写进局部代价地图；
- `radius`：底面半对角线（米），可直接作为圆形膨胀半径 `r_obs + r_robot`。

`cluster_id` 在帧内唯一且稳定（就是输入簇编号），可用作代价地图的 cell 键。
空列表每帧都会发布，DWA 能据此区分"当前无障碍"与"上游没数据"。

### 5.2 dora-moveit2 的规划场景

`obstacles[]` 与 `moveit_msgs/msg/CollisionObject` 字段一一对应：

| `ObstacleList` | `moveit_msgs/CollisionObject` |
| --- | --- |
| `header.frame_id` / `header.timestamp` | `header.frame_id` / `header.stamp` |
| `id` | `id` |
| `pose.position` / `pose.orientation` | `pose.position` / `pose.orientation` |
| `shape: "box"` | `primitives[0].type = BOX` |
| `dimensions.x/y/z`（全长，不是半长） | `primitives[0].dimensions = [x, y, z]` |
| — | `operation = ADD`（由订阅方决定；本节点只发布观测） |

订阅方按 `cluster_id` 做增删（消失的目标要发 `REMOVE`）即可保持场景同步。

### 5.3 与 `LidarRawObject` 字段对照

| `LidarRawObject` | `ObstacleList` |
| --- | --- |
| `bbox_point.{x,y,z}`（8 角点） | `bbox_corners.{x,y,z}`（顺序相同） |
| `lwh.{x,y,z}` | `dimensions.{x,y,z}` |
| `x_pos/y_pos/z_pos` | `pose.position.{x,y,z}` |
| `header.{frame_id,timestamp}` | `header.{frame_id,timestamp}` |
| （无） | `pose.orientation` / `pose.yaw` / `footprint` / `radius` / `quality` |

### 5.4 验证边界（如实说明）

本环境只有 dora 1.2.0 + 本工程，**没有** DORA_NAV 的 DWA 节点与 dora-moveit2 的规划
场景节点，因此：

- 已做：字段与单位按上述映射落地；`obstacle_sink` 在 dora 数据流内校验字段完整性、
  四元数归一、yaw 与四元数一致、`footprint`/`bbox_corners` 与 `dimensions + pose` 几何自洽；
- 未做：真实 DWA / dora-moveit2 订阅运行。**不能写成已验证**。
- 落地时如果要接 ROS 类型，需要一个 `ObstacleList`(JSON) → `moveit_msgs/CollisionObject`
  的转换节点（dora 1.x 节点间传 Arrow IPC，本节点刻意只发 UTF-8 JSON，见 §8）。

## 6. `obstacle_bbox_info` JSON

```json
{"version": "1.0.0", "header": {"frame_id": "lidar", "timestamp": 1735689600.0},
 "input_points": 4719, "invalid_points": 0, "filtered_range_points": 0,
 "clusters": 4, "obstacles": 4, "filtered_small_clusters": 0, "filtered_size_clusters": 0,
 "sparse": 0, "truncated": 0, "degenerate_yaw": 0, "thin": 0,
 "obb_ms": 0.63, "total_ms": 0.68}
```

| 字段 | 说明 |
| --- | --- |
| `input_points` | 输入帧点数 |
| `invalid_points` | 坐标/簇编号非法被丢弃的点数 |
| `filtered_range_points` | 超 `max_range` 被丢弃的点数 |
| `clusters` | 输入中出现的簇数 |
| `obstacles` | 输出障碍物数（= `ObstacleList.count`） |
| `filtered_small_clusters` | 点数不足 `min_cluster_points` 被丢弃的簇数 |
| `filtered_size_clusters` | 尺寸超出 `[min_length..max_length]` 等范围被丢弃的簇数 |
| `sparse` / `truncated` / `degenerate_yaw` / `thin` | 输出障碍物中带对应 flag 的数量 |
| `obb_ms` | 仅包围盒估计 + 过滤（`ObstacleBboxPipeline::process`）耗时 |
| `total_ms` | 解码 + 估计 + 两路 JSON 序列化 + 发送耗时 |

时延用 `std::chrono::steady_clock` 在节点内实测，单帧单次采样。

## 7. 配置项（`config/obstacle_bbox.json`）

| 键 | 默认值 | 说明 |
| --- | --- | --- |
| `frame_id` | `lidar` | 输出的 `header.frame_id` / `pose.frame_id` |
| `min_cluster_points` | `10` | 少于该点数的簇直接丢弃 |
| `max_obstacles` | `128` | 每帧最多输出多少个障碍物（按 `cluster_id` 升序截断） |
| `max_range` | `50.0` | 超过该水平距离的点丢弃（米） |
| `min_length` / `min_width` / `min_height` | `0.10` / `0.05` / `0.08` | 盒体三边下限（米），小于即丢弃 |
| `max_length` / `max_width` / `max_height` | `12.0` / `6.0` / `4.0` | 盒体三边上限（米），大于即丢弃（挡住墙面等大簇） |
| `min_thickness` | `0.10` | 短边补厚下限（米）；触发时打 `thin` |
| `full_points` | `40` | 点数达到该值不再标 `sparse` |
| `voxel_size` | `0.2` | `fill_ratio` 的体素边长（米） |
| `truncated_range_margin` | `2.0` | 距 `max_range` 小于该余量即标 `truncated`（米） |

## 8. 与 dora Arrow 消息的边界

dora 1.x 节点间传 Arrow IPC，但本节点的两个输出都是 UTF-8 JSON 文本，输入是原始字节，
都不使用 Arrow struct。因此 `dora-node.yml` 里刻意不写 `type`：1.1/1.2 的注册类型表里
没有 pointcloud / JSON 类型，写了会直接导致 `dora validate --node-manifest` 失败。
代价是 dora 无法在拓扑层面校验两端格式，这个约定只存在于本文档与 dataflow 的命名里。

## 9. 版本策略

- 输入点簇格式不变（复用 `euclidean_cluster.pointcloud/1`）；
- `ObstacleList` 字段发生不兼容变化时递增 `version` 并在 README 记录；
- 仅新增可选字段时保持主版本不变（下游需容忍未知字段）；
- 节点版本随 CMake `project(VERSION ...)` 发布。
