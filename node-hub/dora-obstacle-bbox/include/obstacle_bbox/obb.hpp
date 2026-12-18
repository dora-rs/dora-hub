#pragma once

#include <vector>

#include "obstacle_bbox/types.hpp"

namespace obstacle_bbox {

/// 估计一个点簇的有向包围盒（Open3D `get_oriented_bounding_box` 的做法：
/// XY 平面 PCA 求主方向，在旋转坐标系下取轴对齐范围）。
///
/// 差异：PCA 只给初值，再用 ±15° 的旋转搜索确定朝向。选择准则见 src/obb.cpp 的
/// selectYaw()：单帧只看到一两个立面时，纯最小面积会因为面积函数平坦而挑到斜切矩形，
/// 因此在"面积接近最小"的候选里取短边最长的一个。yaw 与 dimensions.x/y 按长边优先归一。
/// degenerate_yaw 在 XY 协方差两个特征值近似相等时置 true（朝向不可观测）。
OrientedBox estimateOrientedBox(const std::vector<PointXYZC>& points, bool& degenerate_yaw);

/// 按 center / dimensions / yaw 重算 8 个角点与 4 个底面角点。
void updateBoxCorners(OrientedBox& box);

/// 体素占据比：把包围盒切成 voxel_size 的立方体，返回被点占据的体素占比。
float voxelFillRatio(const std::vector<PointXYZC>& points, const OrientedBox& box,
                     float voxel_size);

/// 偏航角转四元数（只绕 +z）。
Quaternion yawToQuaternion(float yaw);

}  // namespace obstacle_bbox
