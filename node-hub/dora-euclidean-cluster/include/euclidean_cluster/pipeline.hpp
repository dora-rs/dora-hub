#pragma once

#include <vector>

#include "euclidean_cluster/bounding_box.hpp"
#include "euclidean_cluster/polar_grid_cluster.hpp"
#include "euclidean_cluster/types.hpp"

namespace euclidean_cluster {

/// 聚类 + 包围盒 + 目标过滤，对应原始节点的 Callback()。
/// 过滤阈值与判定顺序均沿用原始实现中的固定值。
class EuclideanClusterPipeline {
public:
    explicit EuclideanClusterPipeline(PolarGridConfig config = {});

    ClusterResult process(const std::vector<PointXYZI>& cloud) const;

private:
    bool keepObject(const BoundingBox& box) const;

    PolarGridClusterer clusterer_;
    BoundingBoxCalculator boxer_;
};

}  // namespace euclidean_cluster
