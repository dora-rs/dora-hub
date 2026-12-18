#include "obstacle_bbox/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "obstacle_bbox/cluster_frame.hpp"
#include "obstacle_bbox/obb.hpp"

namespace obstacle_bbox {

namespace {

float horizontalRange(const PointXYZC& point) {
    return std::sqrt(point.x * point.x + point.y * point.y);
}

double elapsedMilliseconds(const std::chrono::steady_clock::time_point& start) {
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace

ObstacleBboxPipeline::ObstacleBboxPipeline(BboxConfig config) : config_(std::move(config)) {}

PipelineResult ObstacleBboxPipeline::process(const std::vector<PointXYZC>& points,
                                             double timestamp) {
    const auto start = std::chrono::steady_clock::now();

    PipelineResult result;
    result.list.header.frame_id = config_.frame_id;
    result.list.header.timestamp = timestamp;
    FrameStats& stats = result.stats;
    stats.input_points = points.size();

    // 按簇编号分组：输入就是 euclidean_cluster 的 clustered_pointcloud，同簇点连续存放，
    // 但这里不假设顺序，统一按编号归组。
    std::unordered_map<int, std::vector<PointXYZC>> groups;
    std::unordered_set<int> clipped_labels;
    groups.reserve(64);
    clipped_labels.reserve(8);
    for (const PointXYZC& point : points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z) ||
            !std::isfinite(point.cluster)) {
            ++stats.invalid_points;
            continue;
        }
        const double label = std::round(static_cast<double>(point.cluster));
        if (label < 0.0 || label > static_cast<double>(kMaxClusterLabel)) {
            ++stats.invalid_points;
            continue;
        }
        if (horizontalRange(point) > config_.max_range) {
            ++stats.filtered_range_points;
            clipped_labels.insert(static_cast<int>(label));
            continue;
        }
        groups[static_cast<int>(label)].push_back(point);
    }

    stats.clusters = groups.size();
    std::vector<int> labels;
    labels.reserve(groups.size());
    for (const auto& entry : groups) {
        labels.push_back(entry.first);
    }
    std::sort(labels.begin(), labels.end());

    for (const int label : labels) {
        if (result.list.obstacles.size() >= config_.max_obstacles) {
            break;
        }
        const std::vector<PointXYZC>& cluster = groups[label];
        if (cluster.size() < config_.min_cluster_points) {
            ++stats.filtered_small_clusters;
            continue;
        }

        bool degenerate_yaw = false;
        OrientedBox box = estimateOrientedBox(cluster, degenerate_yaw);

        // 只看到一个立面时，短边在几何上不可观测（点全在一条直线上），直接输出会得到
        // 零厚度盒体：DWA 的 footprint 面积为 0、规划场景的 box 也退化成面。这里把短边
        // 对称补到 min_thickness，并打上 thin 标识，让下游知道厚度是补出来的。
        bool thin = false;
        if (box.dimensions.y < config_.min_thickness) {
            thin = true;
            box.dimensions.y = config_.min_thickness;
            updateBoxCorners(box);
        }

        if (box.dimensions.x < config_.min_length || box.dimensions.y < config_.min_width ||
            box.dimensions.z < config_.min_height || box.dimensions.x > config_.max_length ||
            box.dimensions.y > config_.max_width || box.dimensions.z > config_.max_height) {
            ++stats.filtered_size_clusters;
            continue;
        }

        double sum_x = 0.0;
        double sum_y = 0.0;
        double sum_z = 0.0;
        float cluster_max_range = 0.0F;
        for (const PointXYZC& point : cluster) {
            sum_x += point.x;
            sum_y += point.y;
            sum_z += point.z;
            cluster_max_range = std::max(cluster_max_range, horizontalRange(point));
        }
        const double count = static_cast<double>(cluster.size());

        Obstacle obstacle;
        obstacle.cluster_id = label;
        obstacle.box = box;
        obstacle.centroid = Vec3f{static_cast<float>(sum_x / count),
                                  static_cast<float>(sum_y / count),
                                  static_cast<float>(sum_z / count)};

        Quality& quality = obstacle.quality;
        quality.point_count = cluster.size();
        quality.fill_ratio = voxelFillRatio(cluster, box, config_.voxel_size);
        quality.sparse = cluster.size() < config_.full_points;
        quality.truncated =
            cluster_max_range >= config_.max_range - config_.truncated_range_margin ||
            clipped_labels.count(label) != 0;
        quality.degenerate_yaw = degenerate_yaw;
        quality.thin = thin;

        const double density = std::min(
            1.0, static_cast<double>(cluster.size()) / static_cast<double>(config_.full_points));
        double score = density;
        score *= quality.truncated ? 0.5 : 1.0;
        score *= quality.degenerate_yaw ? 0.7 : 1.0;
        score *= quality.thin ? 0.6 : 1.0;
        quality.score = static_cast<float>(std::clamp(score, 0.0, 1.0));

        stats.sparse += quality.sparse ? 1 : 0;
        stats.truncated += quality.truncated ? 1 : 0;
        stats.degenerate_yaw += quality.degenerate_yaw ? 1 : 0;
        stats.thin += quality.thin ? 1 : 0;
        result.list.obstacles.push_back(obstacle);
    }

    stats.obstacles = result.list.obstacles.size();
    stats.obb_ms = elapsedMilliseconds(start);
    return result;
}

}  // namespace obstacle_bbox
