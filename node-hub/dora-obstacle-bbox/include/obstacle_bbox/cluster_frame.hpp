#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

#include "obstacle_bbox/types.hpp"

namespace obstacle_bbox {

/// 输入格式与 euclidean_cluster 的 `clustered_pointcloud` 相同：
/// double timestamp + uint32 point_count + N x (float x, y, z, w)，w 为 0 起的簇编号。
/// 小端序、无对齐填充、无 frame_id 字段。
inline constexpr std::size_t kClusterFrameHeaderSize = sizeof(double) + sizeof(std::uint32_t);
inline constexpr std::size_t kClusterFramePointSize = 4 * sizeof(float);

/// 合法的簇编号上限（float32 可精确表示的整数范围内再收紧，防止脏数据撑爆分组表）。
inline constexpr int kMaxClusterLabel = 1000000;

/// 解析簇帧。数据不合法（长度、时间戳、点数、簇编号）时返回 false 且不改动 out。
bool decodeClusterFrame(const char* data, std::size_t data_len, double& timestamp,
                        std::vector<PointXYZC>& out);

/// 序列化簇帧，第 4 个 float 写簇编号。
std::vector<char> encodeClusterFrame(double timestamp, const std::vector<PointXYZC>& points);

/// 读取文本簇文件：每行 "x y z cluster"，空行与 # 开头为注释。
/// 用于离线样例与场景回放。
bool loadClusterText(std::istream& input, std::vector<PointXYZC>& out, std::string& error);

}  // namespace obstacle_bbox
