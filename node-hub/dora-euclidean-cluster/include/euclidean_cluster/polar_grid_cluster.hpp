#pragma once

#include <cstddef>
#include <vector>

#include "euclidean_cluster/types.hpp"

namespace euclidean_cluster {

/// 极坐标栅格聚类参数。
/// 4 个几何/范围参数的默认值与原始 autoware euclidean_cluster 的 PolarGridBase 构造默认值一致：
/// 1°、0.25 m、50 m、0.7 m。
/// 最少点数默认 11，取自原始 cluster.cpp 中 polarUpGrowthCluster() 的固定常量；
/// 最多点数默认 0（不限制），因为原始实现没有上限，只在显式配置时生效。
struct PolarGridConfig {
    /// 角度分辨率（度）。
    float polar_angle_deg{1.0F};
    /// 径向分辨率（米），即聚类距离分辨率。
    float polar_range_size{0.25F};
    /// 超过该半径的点不参与聚类。
    float max_range{50.0F};
    /// 高于该高度的点不参与聚类（相对雷达坐标系）。
    float max_z_height{0.7F};
    /// 一个簇至少包含的点数。
    std::size_t min_cluster_points{11};
    /// 一个簇最多包含的点数；0 表示不限制。
    std::size_t max_cluster_points{0};
};

/// 极坐标栅格 + 连通域标记的聚类实现（移植自 cluster.cpp）。
/// 与原始实现一致：按 (方位角, 半径) 划分栅格，再在栅格图上做 4 邻域连通域标记，
/// 最后把同一标记的原始点归为一个簇，按 label 升序输出。
class PolarGridClusterer {
public:
    explicit PolarGridClusterer(PolarGridConfig config = {});

    std::vector<std::vector<PointXYZI>> cluster(
        const std::vector<PointXYZI>& cloud) const;

private:
    PolarGridConfig config_;
    float polar_min_rad_{0.0F};
    int angle_segments_{0};
    int range_bins_{0};
    std::size_t cell_count_{0};
};

}  // namespace euclidean_cluster
