# dora-pointcloud-to-laserscan (SOW N7 / O-19)

- **算子编号**：`O-19`（点云转激光扫描）
- **版本**：`0.1.0`
- **实现语言 / 运行时**：Python 3.11 + NumPy 向量化 + `dora-rs>=1.1,<2`（纯 CPU，去除 ROS 依赖移植 `ros-perception/pointcloud_to_laserscan` BSD 源码，默认配置内置在包内）
- **坐标系与单位**：默认透传输入点云 `frame_id`（或 `laser_frame`），单位：**米（m）、弧度（rad）、秒（s）**

## 输入与输出声明

| 方向 | 端口 | Arrow 数据结构 | 关键 Metadata |
|---|---|---|---|
| 输入 | `pointcloud` | 自动识别 5 种格式：`dora-hub` 扁平 `float32` (`xyz`/`xyzi`)、`dora-frame-transform`（`#113`）Arrow `StructArray{points: large_binary, width, height}`、`dora-depth-to-pointcloud`（`#115`）`dora_xyzrgb` `StructArray`、`DORA_NAV` `FLIO` v1 二进制、`DORA_NAV` 旧版 `XYZI` 二进制 | `frame_id`, `stamp_ns`, `point_fields` |
| 输出 | `laserscan` | 默认 Arrow `StructArray`（完整 ROS 2 `LaserScan` 字段）；可选 `output_encoding: json` | SOW 7 字段头 + `ranges_size`, `input_points`, `projected_points`, `filled_bins`, `units: m,rad,s` |

## 跨节点契约与适配边界（Issue `#114`）

- **直接兼容**：`dora-depth-to-pointcloud`（`#115`：`dora_xyz`、`dora_xyzrgb`、`dora_nav_xyzi`）、`dora-frame-transform`（`#113`：`StructArray{points: large_binary, width, height}`）及 `DORA_NAV` `FLIO` v1 / `XYZI`。
- **需适配器的格式**：`dora-euclidean-cluster`（`#112`）使用的 `[float64 ts_sec, uint32 count, XYZI...]` 自定义二进制流不属于上述点云布局，如需互通请按 Issue `#114` 约定转换。
- **开源合规**：本节点无 ROS 依赖移植自 `ros-perception/pointcloud_to_laserscan`（`humble` 分支，BSD-3-Clause），完整版权声明见同目录 `THIRD_PARTY_NOTICES.md`。

## 独立运行

```bash
pip install -e node-hub/dora-pointcloud-to-laserscan
pytest node-hub/dora-pointcloud-to-laserscan/tests -v
dora validate --node-manifest node-hub/dora-pointcloud-to-laserscan/dora-node.yml
dora run examples/dora-pointcloud-to-laserscan/dataflow.yml
```
