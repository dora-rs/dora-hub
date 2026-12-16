#include "euclidean_cluster/polar_grid_cluster.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace euclidean_cluster {

namespace {
// 原始实现：MSegs_ = (2 * M_PI + 0.001) / polar_min_rad_，使用 double 计算。
constexpr double kPi = 3.14159265358979323846;

// 派生维度先用 double 计算再收窄为 int：零、负数、NaN/Inf 或超出 int 的取值都无法建立
// 栅格索引（零 bin 会让索引递减到 -1），必须在整数转换前拒绝。
int checkedDimension(double value, const char* name) {
    if (!std::isfinite(value) ||
        value < 1.0 ||
        value > static_cast<double>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("polar grid ") + name +
                                    " must be a positive integer, got " + std::to_string(value));
    }
    return static_cast<int>(value);
}

float azimuth(const PointXYZI& point) {
    float beta = std::atan2(point.y, point.x);
    if (beta < 0.0) {
        beta += 2.0 * kPi;
    }
    if (beta > 2.0 * kPi) {
        beta -= 2.0 * kPi;
    }
    return beta;
}

// 对应原始 PolarGridBase::computeXYDis()。
float planarRange(const PointXYZI& point) {
    return std::sqrt(std::pow(point.x, 2.0F) + std::pow(point.y, 2.0F));
}
}  // namespace

PolarGridClusterer::PolarGridClusterer(PolarGridConfig config) : config_(config) {
    polar_min_rad_ =
        static_cast<float>((config_.polar_angle_deg / 180.0) * kPi);
    angle_segments_ = checkedDimension(
        (2.0 * kPi + 0.001) / static_cast<double>(polar_min_rad_), "angle segment count");
    range_bins_ = checkedDimension(
        (static_cast<double>(config_.max_range) + 0.001) /
            static_cast<double>(config_.polar_range_size),
        "range bin count");

    // 分配前确认 cell 总数可表示且可分配；两个维度此时都至少为 1。
    const std::size_t segment_count = static_cast<std::size_t>(angle_segments_);
    const std::size_t range_bins = static_cast<std::size_t>(range_bins_);
    const std::size_t max_cells = std::vector<std::vector<PointXYZI>>().max_size();
    if (range_bins > max_cells / segment_count) {
        throw std::invalid_argument("polar grid cell count " + std::to_string(range_bins) + " x " +
                                    std::to_string(segment_count) + " is not allocatable");
    }
    cell_count_ = range_bins * segment_count;
}

std::vector<std::vector<PointXYZI>> PolarGridClusterer::cluster(
    const std::vector<PointXYZI>& cloud) const {
    std::vector<std::vector<PointXYZI>> clusters;
    if (cloud.empty()) {
        return clusters;
    }

    const int segment_count = angle_segments_;
    const std::size_t cell_count = cell_count_;
    std::vector<std::vector<PointXYZI>> cells(cell_count);

    // 对应原始 genPolarGrowthGrid()。
    for (const PointXYZI& point : cloud) {
        if (std::isnan(point.x) || std::isnan(point.y) || std::isnan(point.z) ||
            std::isnan(point.intensity)) {
            continue;
        }
        const float range = planarRange(point);
        if (range > config_.max_range) {
            continue;
        }
        if (point.z > config_.max_z_height) {
            continue;
        }

        int angle_index = static_cast<int>(azimuth(point) / polar_min_rad_);
        int range_index = static_cast<int>(range / config_.polar_range_size);
        if (angle_index == segment_count) {
            angle_index--;
        }
        if (range_index == range_bins_) {
            range_index--;
        }
        cells[static_cast<std::size_t>(range_index) * segment_count + angle_index].push_back(
            point);
    }

    // 对应原始 polarGroundCluster() 的栅格占用图 + 4 邻域连通域标记。
    std::vector<std::uint8_t> occupied(cell_count, 0);
    for (std::size_t cell = 0; cell < cell_count; ++cell) {
        occupied[cell] = cells[cell].empty() ? 0 : 1;
    }

    std::vector<int> labels(cell_count, 0);
    int label = 0;
    std::vector<std::pair<int, int>> stack;

    for (int range_index = 0; range_index < range_bins_; ++range_index) {
        for (int angle_index = 0; angle_index < segment_count; ++angle_index) {
            const std::size_t start =
                static_cast<std::size_t>(range_index) * segment_count + angle_index;
            if (occupied[start] == 0 || labels[start] != 0) {
                continue;
            }

            ++label;
            labels[start] = label;
            stack.clear();
            stack.emplace_back(angle_index, range_index);
            while (!stack.empty()) {
                const std::pair<int, int> current = stack.back();
                stack.pop_back();
                for (int next_range = current.second - 1; next_range <= current.second + 1;
                     ++next_range) {
                    if (next_range < 0 || next_range >= range_bins_) {
                        continue;
                    }
                    for (int next_angle = current.first - 1; next_angle <= current.first + 1;
                         ++next_angle) {
                        int wrapped_angle = next_angle;
                        if (wrapped_angle >= segment_count) {
                            wrapped_angle -= segment_count;
                        }
                        if (wrapped_angle < 0) {
                            wrapped_angle += segment_count;
                        }
                        // 原始实现：只有同一行或同一列（4 邻域）才扩展，方位角首尾相接。
                        if (next_range != current.second && wrapped_angle != current.first) {
                            continue;
                        }
                        const std::size_t next =
                            static_cast<std::size_t>(next_range) * segment_count + wrapped_angle;
                        if (occupied[next] == 0 || labels[next] != 0) {
                            continue;
                        }
                        labels[next] = label;
                        stack.emplace_back(wrapped_angle, next_range);
                    }
                }
            }
        }
    }

    // 对应原始 polarUpGrowthCluster()：按标记归并，按 label 升序输出。
    // 原始实现固定丢弃少于 11 点的簇；默认配置保持该行为，最大点数默认不限制。
    std::vector<std::vector<PointXYZI>> grouped(static_cast<std::size_t>(label) + 1);
    for (std::size_t cell = 0; cell < cell_count; ++cell) {
        if (occupied[cell] == 0) {
            continue;
        }
        std::vector<PointXYZI>& target = grouped[static_cast<std::size_t>(labels[cell])];
        target.insert(target.end(), cells[cell].begin(), cells[cell].end());
    }

    for (std::size_t index = 0; index < grouped.size(); ++index) {
        if (grouped[index].size() < config_.min_cluster_points) {
            continue;
        }
        if (config_.max_cluster_points != 0 &&
            grouped[index].size() > config_.max_cluster_points) {
            continue;
        }
        clusters.push_back(std::move(grouped[index]));
    }
    return clusters;
}

}  // namespace euclidean_cluster
