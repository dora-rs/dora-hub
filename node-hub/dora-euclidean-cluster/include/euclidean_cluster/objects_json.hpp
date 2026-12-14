#pragma once

#include <string>
#include <vector>

#include "euclidean_cluster/types.hpp"

namespace euclidean_cluster {

/// LidarRawObject JSON 的 schema 版本，随字段变化递增，详见 docs/interface.md。
inline constexpr const char* kObjectsSchemaVersion = "1.0.0";

/// 序列化检测目标为 JSON，供 dora 输出 LidarRawObject 与离线工具落盘。
/// 结构与原始节点一致，header 使用 dora-nav 的 frame_id/timestamp。
std::string objectsToJson(const CloudHeader& header,
                          const std::vector<LidarRawObject>& objects);

}  // namespace euclidean_cluster
