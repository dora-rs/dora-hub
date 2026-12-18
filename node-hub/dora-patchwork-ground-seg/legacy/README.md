# legacy —— 上游 ROS 侧内容（保留备查，不参与构建）

按 issue 约束：与 ROS 相关的内容（节点包装、消息类型、launch、package.xml、ROS 依赖调用）
**不删除**，而是注释掉或原样保留在这里，方便对照上游实现。

本目录不在 `CMakeLists.txt` 的构建范围内，任何文件都不会被编译。

上游文件里注释与日志字符串中的拼写错误已在原位置改正，其余内容与上游一致；这些改动不涉及
任何可执行逻辑。

| 文件 | 来源 | 处理方式 |
| --- | --- | --- |
| `src/video.cpp` | 上游 `src/video.cpp`（ROS 节点，发布 `/demo/ground`、`/demo/nonground`） | ROS 相关语句逐行注释（`// [ROS]`），算法主循环保留可读 |
| `src/offline_kitti.cpp` | 上游 `src/offline_kitti.cpp`（ROS 离线 KITTI 评估） | 同上；precision/recall 属离线数据集评估，不在 dora 验收口径内 |
| `src/demo.cpp` | 上游仓库里已有的 dora 版 demo | 原样保留（其 ROS 部分原本就是注释），仅加文件头说明 |
| `CMakeLists.ros.txt` | 上游 `CMakeLists.txt` | 原样保留，未参与本工程构建 |
| `README.ros.md` | 上游 `README.md` | 原样保留 |
| `config/params.yaml` | 上游 ROS 参数文件 | 原样保留；本工程参数改为 `config/ground_segmentation.json`，取值一致 |
| `dataflow_ground_filter.yml` | 上游 `dataflow_ground_filter.yml` | 原样保留（当时的 dora 数据流雏形） |
| `lidar_to_ros2.py` | 上游 ROS2 桥接 operator | 原样保留，仅加文件头说明 |
| `rviz/*.rviz` | 上游 RViz 配置 | 原样保留（纯可视化资产） |
| `include/jsk_recognition_msgs/` | 上游 ROS 消息包（`package.xml`、`msg/PolygonArray.msg`） | 原样保留，未参与构建 |
| `include/tools/kitti_loader.hpp`、`pcd_loader.hpp` | 上游离线数据 loader | 原样保留，供 `video.cpp` / `offline_kitti.cpp` 对照 |

## 与 dora 实现的对应关系

| ROS 侧 | dora 侧 |
| --- | --- |
| `ros::NodeHandle::param()` 读 `config/params.yaml` | `config/ground_segmentation.json` + `PatchWorkpp::configure()` |
| `ros::Publisher` 发布 `sensor_msgs::PointCloud2` | `dora_send_output("ground_pointcloud" / "nonground_pointcloud")` |
| `pcl::fromROSMsg` / `pcl::toROSMsg` | `ground_segmentation::decodeXyzi()` / `encodeXyzi()` |
| `ros::spinOnce()` + 回调 | dora 事件循环（`dora_next_event`） |
| `KittiLoader` 读序列目录 | `pointcloud_replay` 读 PCD / 文本 / 二进制点云 |
| RViz 可视化 | dataflow 输出（`ground_sink` 记录 `frames.jsonl`） |

唯一没有搬过来的是 `utils.hpp` 里的 KITTI 语义标签评估（`calculate_precision_recall*`）：
它需要带 label 的 KITTI 数据集，属于离线数据集评估，与“只在 dora 上验证”的口径冲突，
因此只在 `legacy/src/offline_kitti.cpp` 里以注释形式保留。
