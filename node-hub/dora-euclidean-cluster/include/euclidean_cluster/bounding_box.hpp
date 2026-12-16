#pragma once

#include <array>
#include <vector>

#include "euclidean_cluster/types.hpp"

namespace euclidean_cluster {

/// 基于 Hough 主方向的最小面积包围盒（移植自 boxer.cpp）。
class BoundingBoxCalculator {
public:
    BoundingBoxCalculator();

    /// 计算点簇的包围盒。空点簇返回默认构造的包围盒（全 0）。
    BoundingBox compute(const std::vector<PointXYZI>& segment) const;

private:
    float theta_{0.0F};
    std::array<float, 180> tab_cos_{};
    std::array<float, 180> tab_sin_{};
};

}  // namespace euclidean_cluster
