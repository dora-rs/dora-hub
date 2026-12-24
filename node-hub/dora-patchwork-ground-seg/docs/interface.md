# 接口与数据格式

- 节点版本：`ground_segmentation 1.0.0`（CMake `project(... VERSION 1.0.0)`）
- 地面分割信息 JSON schema：`1.0.0`（`ground_segmentation_info` 内的 `version` 字段）
- 点云二进制格式：`ground_segmentation.pointcloud/1`（与 dora-nav 点云约定一致）

## 1. 节点与主题

| 方向 | 主题 | 类型 | 说明 |
| --- | --- | --- | --- |
| 输入 | `pointcloud` | 二进制点云 | 一帧 XYZI 点云（雷达坐标系） |
| 输出 | `ground_pointcloud` | 二进制点云 | 地面点，每帧都发布（可能为 0 点） |
| 输出 | `nonground_pointcloud` | 二进制点云 | 非地面点，每帧都发布（可能为 0 点），直接作为聚类/可通行区域的输入 |
| 输出 | `ground_segmentation_info` | UTF-8 JSON | 点数统计与处理时延，每帧一条，供监控与验收节点使用 |

节点启动参数 `argv[1]` 为配置文件路径（dataflow 里通过 `args` 传入），默认
`../config/ground_segmentation.json`。

**划分完整性约定**：`ground_pointcloud` 与 `nonground_pointcloud` 的并集等于输入帧的
全部点，每个点只出现在其中一路；三者的 `intensity` 逐点原样透传。因此下游可以按坐标
回查某个点被判为地面还是非地面（`tests` 的抽查就是这么做的）。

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

默认 `rate_hz=10`、`loops=5`，时间戳从 `1735689600.0` 起每帧递增 0.1 s。
回放节点输出的帧与真实雷达同格式（第 3 节），地面分割节点无需区分数据来源。

## 2. 坐标系与单位

| 项目 | 约定 |
| --- | --- |
| 坐标系 | 与输入点云一致，默认 `lidar`：x 向前、y 向左、z 向上；节点**不做**坐标变换，输出点与输入点同一坐标系 |
| 传感器高度 | 配置项 `sensor_height`（米），Patchwork++ 用它做种子点筛选与噪声判定；默认 `1.723` |
| 长度 | 米（m）：点坐标、`th_seeds`/`th_dist` 等阈值、时延统计里的偏差 |
| 时间 | 秒（s）：`timestamp` 为 Unix epoch 浮点秒，逐帧透传输入时间戳 |
| 时延 | 毫秒（ms）：`latency_ms.segment` / `latency_ms.processing` |
| 角度 | Patchwork++ 内部角度单位是弧度（rad），不对外输出 |

## 3. 二进制点云格式

小端序，无对齐填充、无 `frame_id` 字段：

```
offset 0   : double  timestamp    // Unix epoch 秒
offset 8   : uint32  point_count
offset 12  : point_count × 16 B   // 每个点 4 × float32
             float x, y, z, intensity
```

- 输入 `pointcloud`：`w` 为 intensity（反射强度，原始量纲随雷达而定，节点只透传）。
- 输出 `ground_pointcloud` / `nonground_pointcloud`：字段与输入逐点一致，`w` 仍是 intensity；
  地面/非地面的区别由**所在 topic** 表达，不额外写标签。
- 合法性：`data_len == 12 + 16 × point_count` 且 `timestamp` 有限，否则整帧丢弃并打印错误。
- 字节布局由 `ground_segmentation::encodeXyzi()` / `decodeXyzi()` 实现，
  `tests/run_dora.sh` 里的验收节点会逐帧解码并核对点数与划分完整性。

## 4. `ground_segmentation_info` JSON

```json
{
  "version": "1.0.0",
  "header": {"frame_id": "lidar", "timestamp": 1735689600.0},
  "counts": {"input": 39330, "ground": 33671, "nonground": 5659},
  "latency_ms": {"segment": 7.96, "processing": 10.16}
}
```

| 字段 | 类型 | 单位 | 说明 |
| --- | --- | --- | --- |
| `version` | string | - | JSON schema 版本，当前 `1.0.0` |
| `header.frame_id` | string | - | 坐标系名，来自配置（默认 `lidar`），不改变坐标数值 |
| `header.timestamp` | number | s | 输入帧时间戳（Unix epoch 秒），与两路点云的帧头一致 |
| `counts.input` | int | 点 | 输入点数 |
| `counts.ground` | int | 点 | 地面点数 |
| `counts.nonground` | int | 点 | 非地面点数，`ground + nonground == input` |
| `latency_ms.segment` | number | ms | 调用 Patchwork++ `estimate_ground()` 的墙钟耗时 |
| `latency_ms.processing` | number | ms | 本帧端到端耗时：解码 + 分割 + 两路点云编码（不含发送 info 本身） |

## 5. 配置项

配置文件为 JSON，与 `include/patchworkpp` 里构造函数硬编码的默认值逐项一致：

| 键 | 默认值 | 说明 |
| --- | --- | --- |
| `frame_id` | `lidar` | info JSON 的坐标系名 |
| `verbose` | `false` | Patchwork++ 调试打印 |
| `sensor_height` | `1.723` | 传感器离地高度（m），用于自适应种子筛选与反射噪声判定 |
| `num_iter` | `3` | R-GPF / R-VPF 迭代次数 |
| `num_lpr` | `20` | 最低点代表（LPR）取点数 |
| `num_min_pts` | `10` | 每个 patch 参与拟合的最少点数，低于该值的 patch 全部判为非地面 |
| `th_seeds` | `0.3` | 初始种子高度阈值（m） |
| `th_dist` | `0.125` | 地面厚度阈值（m） |
| `th_seeds_v` | `0.25` | 垂直结构种子阈值（m） |
| `th_dist_v` | `0.0` | 垂直结构厚度阈值（m） |
| `uprightness_thr` | `0.707` | 法向竖直度阈值（cos 值），地面似然估计用 |
| `adaptive_seed_selection_margin` | `-1.2` | 近区种子下界系数（相对 `sensor_height`） |
| `RNR_ver_angle_thr` | `15.0` | 反射噪声的垂直角阈值（度） |
| `RNR_intensity_thr` | `0.2` | 反射噪声的强度阈值 |
| `enable_RNR` | `true` | 反射噪声去除（RNR） |
| `enable_RVPF` | `true` | 区域垂直面拟合（R-VPF） |
| `enable_TGR` | `true` | 时序地面回判（TGR） |

`min_range` / `max_range`（默认 2.7 / 80 m）决定 CZM 的分区分环几何，属于核心参数，
不通过配置修改；超过 `max_range` 或小于 `min_range` 的点直接判为非地面。

## 6. 版本策略

- 点云格式或 JSON 字段发生不兼容变化时，递增对应 `version` 并在 README 记录；
- 仅新增可选字段时保持主版本不变；
- 节点版本随 CMake `project(VERSION ...)` 发布；本文件与 `config/*.json` 中的默认值
  必须与 `include/patchworkpp` 的构造函数默认值保持一致。
