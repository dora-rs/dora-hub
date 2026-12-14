# 接口与数据格式

- 节点版本：`euclidean_cluster 1.0.0`（CMake `project(... VERSION 1.0.0)`）
- 目标 JSON schema：`1.0.0`（`LidarRawObject` 内的 `version` 字段）
- 点云二进制格式：`euclidean_cluster.pointcloud/1`

## 1. 节点与主题

| 方向 | 主题 | 类型 | 说明 |
| --- | --- | --- | --- |
| 输入 | `pointcloud` | 二进制点云 | 非地面点云（XYZI），每帧一个消息 |
| 输出 | `LidarRawObject` | UTF-8 JSON | 目标列表；**没有簇时不发布**（与原始实现一致） |
| 输出 | `clustered_pointcloud` | 二进制点云 | 簇内点云；每帧都发布（可能为 0 点） |

节点启动参数 `argv[1]` 为配置文件路径；配置项见项目 README。

### 离线雷达回放入口（`pointcloud_replay`）

`pointcloud_replay` 用离线点云文件替代真实雷达，作为 `pointcloud` 的输入源：

```bash
pointcloud_replay <cloud.pcd|cloud.xyz|cloud.txt|cloud.bin> [rate_hz] [loops]
```

| 输入 | 说明 |
| --- | --- |
| `.pcd` | PCD v0.7，`DATA ascii` 或 `DATA binary`；字段需包含 `x/y/z`（`TYPE F`、`SIZE 4`、`COUNT 1`），`intensity` 可选，缺失时置 0 |
| `.bin` | dora 点云二进制帧（同上第 3 节，含 12 字节帧头） |
| 其它扩展名 | 文本点云，每行 `x y z [intensity]`（空白分隔，`#` 开头为注释） |

默认 `rate_hz=10`、`loops=3`，时间戳从 `1735689600.0` 起每帧递增 0.1 s。
回放节点输出的帧与真实雷达同格式（第 3 节），聚类节点无需区分数据来源。

## 2. 坐标系与单位

| 项目 | 约定 |
| --- | --- |
| 坐标系 | 与输入点云一致，默认 `lidar`：x 向前、y 向左、z 向上；节点不做坐标变换 |
| `frame_id` | 输出 JSON 的 `header.frame_id`，来自配置（默认 `lidar`），不改变坐标数值 |
| 长度 | 米（m）：点坐标、包围盒 `lwh`、`bbox_point` |
| 时间 | 秒（s）：Unix epoch 浮点秒，逐帧透传输入时间戳 |
| 角度 | 内部主方向为弧度（rad），不对外输出 |

目标过滤的俯视面积为 m²。

## 3. 二进制点云格式

小端序，无对齐填充、无 `frame_id` 字段：

```
offset 0   : double  timestamp    // Unix epoch 秒
offset 8   : uint32  point_count
offset 12  : point_count × 16 B   // 每个点 4 × float32
             float x, y, z, w
```

- 输入 `pointcloud`：`w` 为 intensity，节点只使用 x/y/z，intensity 仅参与非 NaN 校验。
- 输出 `clustered_pointcloud`：`w` 为簇编号（从 0 开始，按簇输出顺序），
  下游可据此着色或分组；簇编号不写入 JSON。
- 合法性：`data_len == 12 + 4 × point_count` 且 `timestamp` 有限，否则整帧丢弃并打印错误。
- 簇编号是 float32 精确表示的整数，实际簇数上限远小于 2^24。

字节布局由 `euclidean_cluster::encodeXyzi()` / `decodeXyzi()` 实现，dora 上的验收
（`tests/run_dora.sh`）会逐帧解码 `clustered_pointcloud` 并核对点数。
`BUILD_DEV_TESTS=ON` 时的 `test_pointcloud_codec` 只是开发自检，不作为验收依据。

## 4. `LidarRawObject` JSON

```json
{
  "version": "1.0.0",
  "header": {
    "frame_id": "lidar",
    "timestamp": 1735689600.0
  },
  "objs": [
    {
      "bbox_point": {
        "x": [7.0, 9.0, 9.0, 7.0, 7.0, 9.0, 9.0, 7.0],
        "y": [1.5, 1.5, 2.5, 2.5, 1.5, 1.5, 2.5, 2.5],
        "z": [0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.5]
      },
      "lwh": {"x": 2.02, "y": 1.03, "z": 0.40},
      "x_pos": 8.0,
      "y_pos": 2.0,
      "z_pos": 0.30
    }
  ]
}
```

字段说明：

| 字段 | 类型 | 单位 | 说明 |
| --- | --- | --- | --- |
| `version` | string | - | JSON schema 版本 |
| `header.frame_id` | string | - | 坐标系名，来自配置 |
| `header.timestamp` | number | s | 输入帧时间戳（Unix epoch 秒） |
| `objs` | array | - | 目标列表，可能为空数组 |
| `bbox_point.x/y/z` | 8 × number | m | 包围盒角点，0-3 为底面（z=min），4-7 为顶面，顺序与 0-3 对应 |
| `lwh` | object | m | `x` 为长边，`y` 为短边，`z` 为高（与原始 `LidarRawObject` 一致） |
| `x_pos/y_pos/z_pos` | number | m | 包围盒中心 |

说明：

- `lwh.x >= lwh.y`；主方向按 1° 分辨率 Hough 估计。
- 与原始实现的差异仅在 `header`：原始为 `frame_id/cnt/stamp`（纳秒、ROS seq），
  当前点云格式没有 seq，因此使用 `timestamp`（秒）。
- 无簇时节点不发布该主题；下游需容忍缺帧。

## 5. 版本策略

- 点云格式或 JSON 字段发生不兼容变化时，递增 `version` 并在 README 记录；
- 仅新增可选字段时保持主版本不变；
- 节点版本随 CMake `project(VERSION ...)` 发布。
