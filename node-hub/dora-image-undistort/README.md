# dora-image-undistort (SOW N7 / O-03)

- **算子编号**：`O-03`（图像去畸变）
- **版本**：`0.1.0`
- **实现语言 / 运行时**：Python 3.11 + OpenCV (`cv2.initUndistortRectifyMap` / `cv2.remap`) + `dora-rs==1.1.0`（纯 CPU）
- **坐标系与单位**：默认 `camera_color_optical_frame`（相机光学系），像素坐标

## 输入与输出声明

| 方向 | 端口 | Arrow 数据结构 | 关键 Metadata |
|---|---|---|---|
| 输入 | `image` | `uint8` 1D 数组（支持 `bgr8`/`rgb8`/`mono8`/`jpeg`/`png`） | `width`, `height`, `encoding`, `stamp_ns`（兼容 `timestamp`） |
| 输出 | `image` | `uint8` 1D 数组（非压缩 `bgr8`/`rgb8`/`mono8`） | SOW 7 字段头（`frame_id`, `child_frame`, `stamp_ns`, `header_seq`, `source`, `validity`, `reason`）+ 输出内参声明（`camera_model`, `camera_matrix`, `focal`, `principal_point`, `distortion_coeffs`）+ `primitive: image` |

## 独立运行

```bash
pip install -e node-hub/dora-image-undistort
pytest node-hub/dora-image-undistort/tests -v
dora validate --node-manifest node-hub/dora-image-undistort/dora-node.yml
dora run examples/dora-image-undistort/dataflow.yml
```
