#include "euclidean_cluster/pipeline.hpp"

#include <cstddef>
#include <utility>

namespace euclidean_cluster {

namespace {
// 原始 main.cpp Callback() 中的固定阈值。
constexpr float kMaxFootprintArea = 30.0F;
constexpr float kMaxLengthWidthRatio = 4.0F;
constexpr float kMinWidthForRatio = 0.1F;
constexpr float kMinAllDimensions = 0.4F;
constexpr float kMinDimension = 0.1F;
}  // namespace

EuclideanClusterPipeline::EuclideanClusterPipeline(PolarGridConfig config)
    : clusterer_(config), boxer_() {}

ClusterResult EuclideanClusterPipeline::process(
    const std::vector<PointXYZI>& cloud) const {
    ClusterResult result;
    const std::vector<std::vector<PointXYZI>> clusters = clusterer_.cluster(cloud);
    result.cluster_count = clusters.size();

    for (std::size_t cluster_index = 0; cluster_index < clusters.size(); ++cluster_index) {
        const std::vector<PointXYZI>& cluster = clusters[cluster_index];
        result.clustered_points.reserve(result.clustered_points.size() + cluster.size());
        for (const PointXYZI& point : cluster) {
            // 输出点云的 intensity 写入簇编号（dora 点云格式适配，见 README）。
            result.clustered_points.push_back(
                PointXYZI{point.x, point.y, point.z, static_cast<float>(cluster_index)});
        }

        const BoundingBox box = boxer_.compute(cluster);
        if (!keepObject(box)) {
            continue;
        }

        LidarRawObject object;
        for (std::size_t i = 0; i < 8; ++i) {
            object.corners[i] = box.corners[i];
        }
        object.lwh = box.size;
        object.position = box.center;
        result.objects.push_back(object);
    }

    return result;
}

// 与原始 Callback() 的过滤条件、顺序完全一致。
bool EuclideanClusterPipeline::keepObject(const BoundingBox& box) const {
    if (box.size.x * box.size.y > kMaxFootprintArea) {
        return false;
    }
    if (box.size.x / box.size.y > kMaxLengthWidthRatio && box.size.y < kMinWidthForRatio) {
        return false;
    }
    if (box.size.x < kMinAllDimensions && box.size.y < kMinAllDimensions &&
        box.size.z < kMinAllDimensions) {
        return false;
    }
    if (box.size.x < kMinDimension || box.size.z < kMinDimension) {
        return false;
    }
    return true;
}

}  // namespace euclidean_cluster
