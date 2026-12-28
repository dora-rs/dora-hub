#pragma once

#include <cstddef>
#include <string>

#include "point_cloud_filter/pipeline.hpp"
#include "point_cloud_filter/types.hpp"

namespace point_cloud_filter {

/// `filter_stats` 的 JSON schema 版本。
inline constexpr const char* kFilterStatsSchemaVersion = "1.0.0";

/// 生成一帧的统计 JSON（UTF-8 文本，每帧一条）。
/// `processing_ms` 是节点侧端到端耗时（解码 + 滤波 + 编码），`result.filter_ms`
/// 只包含滤波流水线本身。
std::string filterStatsToJson(const CloudHeader& header, std::size_t frame_index,
                              const FrameResult& result, double processing_ms,
                              const CumulativeStats& cumulative);

}  // namespace point_cloud_filter
