# dora-lift-2d-to-3d (SOW N7 / O-13)

- **算子编号**：`O-13`（2D → 3D 提升）
- **版本**：`0.1.0`
- **实现语言 / 运行时**：Python 3.11 + NumPy 向量化 + `dora-rs>=1.1,<2`（纯 CPU，默认配置内置在包内，支持脱离源码目录运行）
- **坐标系与单位**：`camera_color_optical_frame`（相机光学系），单位：**米（m）**

## 输入与输出声明

| 方向 | 端口 | Arrow 数据结构 | 关键 Metadata |
|---|---|---|---|
| 输入 | `bbox` | 主格式对齐 `dora-yolo` StructArray（`bbox`, `conf`, `labels`）；兼容扁平 4N 数组与 JSON | `format: xyxy\|xywh`, `stamp_ns` |
| 输入 | `depth` | `uint16`（mm）或 `float32`（m），按 `stamp_ns` 缓冲对齐；自动采用 `dora-image-undistort`（`#110`）输出携带的校正后相机内参 | `width`, `height`, `stamp_ns`, `depth_scale`, `camera_matrix` |
| 输入（可选） | `pointcloud` | 直接兼容 `dora-depth-to-pointcloud`（`#115`: `dora_xyz` / `dora_xyzrgb` / `dora_nav_xyzi`）、`dora-frame-transform`（`#113`: Arrow `StructArray{points: large_binary, width, height}`）与 `DORA_NAV` 二进制点云 | `stamp_ns`, `frame_id`, `point_fields` |
| 输入（可选） | `image` | 仅监听 `dora-image-undistort`（`#110`）输出 metadata 自动同步校正后内参 | `camera_matrix`, `focal`, `principal_point` |
| 输入（可选） | `masks` | 扁平 `bool`/`float32` 实例分割掩码（兼容 `O-12` SAM 2 与 `dora-object-to-pose`） | `labels`, `conf`, `stamp_ns` |
| 输出 | `detections3d` | Arrow `StructArray`（`label`, `confidence`, `x/y/z`, `size_x/y/z`, `bbox_2d`, `valid_depth_points`, `valid_depth_ratio`, `item_validity`, `item_reason`） | SOW 7 字段头 + `detection_count`, `low_confidence_count`, `depth_source`, `sync_diff_ms`, `units: m` |
| 输出 | `boxes3d` | 兼容 `dora-rerun` 的 `center_size` 3D 框投影 | `primitive: boxes3d`, `format: center_size` |

## 跨节点契约与适配边界（Issue `#114`）

- **直接兼容**：`dora-image-undistort`（`#110` `depth`/`image`）、`dora-depth-to-pointcloud`（`#115` 全部 3 种点云格式）、`dora-frame-transform`（`#113` `StructArray{points: large_binary, width, height}`）、`dora-yolo`（`bbox` StructArray `xyxy`/`xywh`）与 `dora-rerun`（`boxes3d`）。
- **需适配器的格式**：`dora-euclidean-cluster`（`#112`）使用的 `[float64 ts_sec, uint32 count, XYZI...]` 自定义二进制流不属于上述点云布局，如需互通请通过 Issue `#114` 约定适配器转换。

## 独立运行

```bash
pip install -e node-hub/dora-lift-2d-to-3d
pytest node-hub/dora-lift-2d-to-3d/tests -v
dora validate --node-manifest node-hub/dora-lift-2d-to-3d/dora-node.yml
dora run examples/dora-lift-2d-to-3d/dataflow.yml
```
