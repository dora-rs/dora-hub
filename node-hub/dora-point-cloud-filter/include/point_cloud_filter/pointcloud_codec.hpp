#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

#include "point_cloud_filter/types.hpp"

namespace point_cloud_filter {

/// dora-nav 点云二进制格式：double timestamp + uint32 point_count + N x (4 x float)。
inline constexpr std::size_t kPointCloudHeaderSize =
    sizeof(double) + sizeof(std::uint32_t);
inline constexpr std::size_t kPointCloudPointSize = 4 * sizeof(float);

/// 解析 XYZI 二进制帧。数据不合法（长度、时间戳、点数）时返回 false 且不修改 out。
bool decodeXyzi(const char* data, std::size_t data_len, PointCloudFrame& out);

/// 序列化 XYZI 二进制帧，第 4 个 float 写 intensity。
std::vector<char> encodeXyzi(const PointCloudFrame& frame);

/// 读取文本点云：每行 "x y z [intensity]"，空行与 # 开头为注释。
/// 用于离线样例与单元测试。
bool loadXyziText(std::istream& input, double timestamp, const std::string& frame_id,
                  PointCloudFrame& out, std::string& error);

/// 读取 PCD 点云（ascii 或 binary，float32 的 x/y/z + 可选 intensity）。
/// 用于雷达离线回放与验收侧真值比对：录包转出的 PCD 可直接作为 dataflow 输入源。
bool loadPcd(std::istream& input, double timestamp, const std::string& frame_id,
             PointCloudFrame& out, std::string& error);

}  // namespace point_cloud_filter
