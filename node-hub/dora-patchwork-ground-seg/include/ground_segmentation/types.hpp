#pragma once

#include <string>
#include <vector>

namespace ground_segmentation {

/// dora 节点侧的点类型：与输入/输出 XYZI 二进制帧的 4 个 float 一一对应。
struct PointXYZI {
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
    float intensity = 0.0F;
};

using PointCloud = std::vector<PointXYZI>;

struct CloudHeader {
    std::string frame_id;
    double timestamp = 0.0;
};

struct PointCloudFrame {
    CloudHeader header;
    PointCloud points;
};

/// 一帧地面分割结果。ground + nonground 覆盖输入点云的每一个点（各点只出现一次）。
struct SegmentationResult {
    PointCloud ground;
    PointCloud nonground;
    double segment_ms = 0.0;
};

/// 节点版本（与 CMake project(... VERSION ...) 一致）。
inline constexpr const char *kNodeVersion = "1.0.0";
/// 地面分割信息 JSON 的 schema 版本。
inline constexpr const char *kSegmentationInfoSchemaVersion = "1.0.0";

}  // namespace ground_segmentation
