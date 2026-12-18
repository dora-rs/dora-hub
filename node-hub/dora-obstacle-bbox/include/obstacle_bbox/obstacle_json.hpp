#pragma once

#include <string>

#include "obstacle_bbox/types.hpp"

namespace obstacle_bbox {

/// `ObstacleList` JSON 的 schema 版本，随不兼容字段变化递增，详见 docs/interface.md。
inline constexpr const char* kObstacleListSchemaVersion = "1.0.0";

/// 序列化障碍物列表（每帧都发布，允许空列表）。
std::string obstacleListToJson(const ObstacleList& list);

/// 序列化每帧统计（`obstacle_bbox_info`），额外带上整帧处理耗时。
std::string statsToJson(const Header& header, const FrameStats& stats, double total_ms);

}  // namespace obstacle_bbox
