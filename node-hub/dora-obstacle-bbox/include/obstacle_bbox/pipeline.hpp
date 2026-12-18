#pragma once

#include <vector>

#include "obstacle_bbox/types.hpp"

namespace obstacle_bbox {

struct PipelineResult {
    ObstacleList list;
    FrameStats stats;
};

/// 点簇 → 障碍物列表。纯 C++17，无第三方依赖，可脱离 dora 单测。
class ObstacleBboxPipeline {
public:
    explicit ObstacleBboxPipeline(BboxConfig config);

    PipelineResult process(const std::vector<PointXYZC>& points, double timestamp);

    const BboxConfig& config() const { return config_; }

private:
    BboxConfig config_;
};

}  // namespace obstacle_bbox
