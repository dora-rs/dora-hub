#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace point_cloud_filter {

/// 单个点，字段顺序与 dora-nav 驱动的 XYZI 点云一致（4 x float）。
/// intensity 在本节点里原样透传（滤波只改变点的集合，不改变点的量纲）。
struct PointXYZI {
    float x{0.0F};
    float y{0.0F};
    float z{0.0F};
    float intensity{0.0F};
};

/// 点云帧头。时间戳为 Unix epoch 秒（double），逐帧透传输入时间戳。
struct CloudHeader {
    std::string frame_id{"lidar"};
    double timestamp{0.0};
};

struct PointCloudFrame {
    CloudHeader header;
    std::vector<PointXYZI> points;
};

}  // namespace point_cloud_filter
