#include "euclidean_cluster/bounding_box.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace euclidean_cluster {

namespace {
// 原始 boxer.cpp 中的固定值。
constexpr float kPi = 3.14159265358979323846F;
constexpr std::size_t kMaxHoughPoints = 600;
constexpr float kHoughGridSize = 0.1F;
}  // namespace

BoundingBoxCalculator::BoundingBoxCalculator() {
    // 原始 init()：theta_ = CV_PI / 180，numangle = cvRound(CV_PI / theta_) = 180。
    theta_ = kPi / 180.0F;
    float angle = 0.0F;
    for (std::size_t n = 0; n < tab_sin_.size(); ++n) {
        tab_sin_[n] = std::sin(angle);
        tab_cos_[n] = std::cos(angle);
        angle += theta_;
    }
}

BoundingBox BoundingBoxCalculator::compute(const std::vector<PointXYZI>& segment) const {
    if (segment.empty()) {
        return BoundingBox{};
    }

    float min_x = std::numeric_limits<float>::max();
    float min_y = std::numeric_limits<float>::max();
    float min_z = std::numeric_limits<float>::max();
    float max_x = std::numeric_limits<float>::lowest();
    float max_y = std::numeric_limits<float>::lowest();
    float max_z = std::numeric_limits<float>::lowest();
    for (const PointXYZI& point : segment) {
        min_x = std::min(min_x, point.x);
        min_y = std::min(min_y, point.y);
        min_z = std::min(min_z, point.z);
        max_x = std::max(max_x, point.x);
        max_y = std::max(max_y, point.y);
        max_z = std::max(max_z, point.z);
    }

    // 点数过多时等间隔抽稀，降低 Hough 变换开销（原始实现相同）。
    std::vector<PointXYZI> sparse;
    const std::size_t step = std::max<std::size_t>(
        1, static_cast<std::size_t>(
               std::ceil(static_cast<float>(segment.size()) / kMaxHoughPoints)));
    if (step > 1) {
        sparse.reserve(segment.size() / step + 1);
        for (std::size_t i = 0; i < segment.size(); i += step) {
            sparse.push_back(segment[i]);
        }
    } else {
        sparse = segment;
    }

    const float range_x = max_x - min_x;
    const float range_y = max_y - min_y;
    const float grid_size_inv = 1.0F / kHoughGridSize;
    const int grid_width = static_cast<int>(std::ceil(range_x * grid_size_inv));
    const int grid_height = static_cast<int>(std::ceil(range_y * grid_size_inv));

    // 只取高度较低的点参与主方向估计，避免高处噪声干扰（原始实现相同）。
    std::vector<std::uint8_t> grid(static_cast<std::size_t>(grid_height + 1) *
                                       static_cast<std::size_t>(grid_width + 1),
                                   0);
    for (const PointXYZI& point : sparse) {
        if (point.z - min_z >= (max_z - min_z) * 0.7F) {
            continue;
        }
        const int row = static_cast<int>((point.y - min_y) * grid_size_inv);
        const int column = static_cast<int>((point.x - min_x) * grid_size_inv);
        grid[static_cast<std::size_t>(row) * static_cast<std::size_t>(grid_width + 1) +
             static_cast<std::size_t>(column)] = 1;
    }

    const int numangle = static_cast<int>(tab_sin_.size());
    const int numrho = static_cast<int>(
        std::nearbyint(((range_x + range_y) * 2.0F + 1.0F) * grid_size_inv));
    const int accumulator_size = (numangle + 2) * (numrho + 2);
    std::vector<int> accumulator(static_cast<std::size_t>(accumulator_size), 0);

    // 累加器下标与原始实现保持一致：r 偏移 (numrho - 1) / 2，额外留 1 个边界。
    const int r_shift = static_cast<int>((numrho - 1) * 0.5F);
    for (int row = 0; row <= grid_height; ++row) {
        for (int column = 0; column <= grid_width; ++column) {
            if (grid[static_cast<std::size_t>(row) *
                         static_cast<std::size_t>(grid_width + 1) +
                     static_cast<std::size_t>(column)] == 0) {
                continue;
            }
            for (int n = 0; n < numangle; ++n) {
                const int r = static_cast<int>(
                                  std::nearbyint(static_cast<float>(column) * tab_cos_[n] +
                                                 static_cast<float>(row) * tab_sin_[n])) +
                              r_shift;
                ++accumulator[static_cast<std::size_t>(n + 1) *
                                  static_cast<std::size_t>(numrho + 2) +
                              static_cast<std::size_t>(r + 1)];
            }
        }
    }

    int max_votes = 0;
    int max_index = -1;
    for (int i = 0; i < accumulator_size; ++i) {
        if (accumulator[static_cast<std::size_t>(i)] > max_votes) {
            max_votes = accumulator[static_cast<std::size_t>(i)];
            max_index = i;
        }
    }

    // 原始实现直接使用 idx_max（无投票时为 -1）计算主方向，不做回退。
    const float angle = static_cast<float>(max_index / (numrho + 2) - 1) * theta_;

    // 按主方向旋转点云，在旋转坐标系下取轴对齐包围盒。
    const float cos_angle = std::cos(-angle);
    const float sin_angle = std::sin(-angle);
    const float center_x = (min_x + max_x) * 0.5F;
    const float center_y = (min_y + max_y) * 0.5F;

    std::vector<float> rotated_x(sparse.size());
    std::vector<float> rotated_y(sparse.size());
    for (std::size_t i = 0; i < sparse.size(); ++i) {
        const float x = sparse[i].x - center_x;
        const float y = sparse[i].y - center_y;
        rotated_x[i] = x * cos_angle - y * sin_angle;
        rotated_y[i] = x * sin_angle + y * cos_angle;
    }

    const auto [min_x_it, max_x_it] =
        std::minmax_element(rotated_x.begin(), rotated_x.end());
    const auto [min_y_it, max_y_it] =
        std::minmax_element(rotated_y.begin(), rotated_y.end());
    const float rotated_min_x = *min_x_it;
    const float rotated_max_x = *max_x_it;
    const float rotated_min_y = *min_y_it;
    const float rotated_max_y = *max_y_it;

    Vec3f corners_2d[4];
    corners_2d[0] = Vec3f{rotated_min_x, rotated_min_y, 0.0F};
    corners_2d[1] = Vec3f{rotated_max_x, rotated_min_y, 0.0F};
    corners_2d[2] = Vec3f{rotated_max_x, rotated_max_y, 0.0F};
    corners_2d[3] = Vec3f{rotated_min_x, rotated_max_y, 0.0F};

    const float back_cos = std::cos(angle);
    const float back_sin = std::sin(angle);
    for (Vec3f& corner : corners_2d) {
        const float x = corner.x * back_cos - corner.y * back_sin + center_x;
        const float y = corner.x * back_sin + corner.y * back_cos + center_y;
        corner.x = x;
        corner.y = y;
    }

    // 规范化角点顺序，保证 0-3 与 4-7 一一对应且绕向一致（原始实现相同）。
    Vec3f reordered[4];
    if (corners_2d[0].y > corners_2d[2].y) {
        if (corners_2d[0].x > corners_2d[2].x) {
            reordered[0] = corners_2d[2];
            reordered[1] = corners_2d[3];
            reordered[2] = corners_2d[0];
            reordered[3] = corners_2d[1];
        } else {
            reordered[0] = corners_2d[1];
            reordered[1] = corners_2d[2];
            reordered[2] = corners_2d[3];
            reordered[3] = corners_2d[0];
        }
        for (std::size_t i = 0; i < 4; ++i) {
            corners_2d[i] = reordered[i];
        }
    } else if (corners_2d[0].y < corners_2d[2].y && corners_2d[0].x > corners_2d[2].x) {
        reordered[0] = corners_2d[3];
        reordered[1] = corners_2d[0];
        reordered[2] = corners_2d[1];
        reordered[3] = corners_2d[2];
        for (std::size_t i = 0; i < 4; ++i) {
            corners_2d[i] = reordered[i];
        }
    }

    BoundingBox box;
    for (std::size_t i = 0; i < 4; ++i) {
        box.corners[i] = Vec3f{corners_2d[i].x, corners_2d[i].y, min_z};
        box.corners[i + 4] = Vec3f{corners_2d[i].x, corners_2d[i].y, max_z};
    }

    box.center = Vec3f{(box.corners[0].x + box.corners[6].x) * 0.5F,
                       (box.corners[0].y + box.corners[6].y) * 0.5F,
                       (box.corners[0].z + box.corners[6].z) * 0.5F};
    box.size = Vec3f{rotated_max_x - rotated_min_x, rotated_max_y - rotated_min_y,
                     max_z - min_z};
    box.angle = angle;

    // 保证 size.x 为长边。
    if (box.size.x < box.size.y) {
        std::swap(box.size.x, box.size.y);
        box.angle += kPi * 0.5F;
    }
    return box;
}

}  // namespace euclidean_cluster
