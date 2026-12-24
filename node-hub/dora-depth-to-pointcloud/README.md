# dora-depth-to-pointcloud (SOW N7 / O-04)

- **算子编号**：`O-04`（深度图转点云）
- **版本**：`0.1.0`
- **实现语言 / 运行时**：Python 3.11 + 纯 NumPy 向量化反投影 + `dora-rs>=1.1,<2`（运行期零 Open3D 依赖，默认配置内置在包内，支持脱离源码目录运行）
- **坐标系与单位**：`camera_depth_optical_frame`（相机光学系：X 右、Y 下、Z 前），单位：**米（m）**

## 输入与输出声明

| 方向 | 端口 | Arrow 数据结构 | 关键 Metadata |
|---|---|---|---|
| 输入 | `depth` | `uint16`（毫米，兼容 `dora-pyrealsense`）或 `float32`（米，兼容 `dora-pyorbbecksdk`） | `width`, `height`, `stamp_ns`（缺失时自动回退读 `config.yaml`） |
| 输入（可选） | `image` | `uint8` 1D 数组（启用 `with_color: true` 时使用） | `width`, `height`, `encoding`, `stamp_ns` |
| 输出 | `pointcloud` | 默认扁平 `float32` `[x,y,z,...]`（可选 `dora_xyzrgb` / `dora_nav_xyzi`） | SOW 7 字段头 + `valid_point_count`, `invalid_depth_count`, `zero_or_neg_count`, `nonfinite_count`, `out_of_range_count`, `units: m`, `primitive: points3d` |

## 独立运行

```bash
pip install -e node-hub/dora-depth-to-pointcloud
pytest node-hub/dora-depth-to-pointcloud/tests -v
dora validate --node-manifest node-hub/dora-depth-to-pointcloud/dora-node.yml
dora run examples/dora-depth-to-pointcloud/dataflow.yml
```
