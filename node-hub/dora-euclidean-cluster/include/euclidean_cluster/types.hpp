#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace euclidean_cluster {

/// 单个点，字段顺序与 dora-nav 驱动的 XYZI 点云一致（4 x float）。
struct PointXYZI {
    float x{0.0F};
    float y{0.0F};
    float z{0.0F};
    float intensity{0.0F};
};

struct Vec3f {
    float x{0.0F};
    float y{0.0F};
    float z{0.0F};
};

/// 点云帧头。与 dora-nav 的驱动/坐标转换节点一致：时间戳为秒（double）。
struct CloudHeader {
    std::string frame_id{"lidar"};
    double timestamp{0.0};
};

struct PointCloudFrame {
    CloudHeader header;
    std::vector<PointXYZI> points;
};

/// 拟合得到的包围盒，size.x 为长边、size.y 为短边。
struct BoundingBox {
    Vec3f corners[8]{};
    Vec3f size{};
    Vec3f center{};
    float angle{0.0F};
};

/// 对外发布的检测目标（字段与原始 euclidean_cluster 的 LidarRawObject 保持一致）。
struct LidarRawObject {
    Vec3f corners[8]{};
    Vec3f lwh{};
    Vec3f position{};
};

/// 一帧聚类结果：objects 是经过尺寸过滤的目标，clustered_points 用于可视化。
/// clustered_points 的 intensity 字段存放簇编号（0 起），便于下游按编号着色。
struct ClusterResult {
    std::vector<LidarRawObject> objects;
    std::vector<PointXYZI> clustered_points;
    std::size_t cluster_count{0};
};

}  // namespace euclidean_cluster
