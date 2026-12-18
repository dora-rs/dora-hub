#include "obstacle_bbox/cluster_frame.hpp"

#include <cmath>
#include <cstring>
#include <istream>
#include <sstream>
#include <string>
#include <utility>

namespace obstacle_bbox {

namespace {
/// 单帧点数上限：防止脏数据（长度正确但 count 填成天文数字）撑爆内存。
constexpr std::uint32_t kMaxPointCount = 5000000U;
}  // namespace

bool decodeClusterFrame(const char* data, std::size_t data_len, double& timestamp,
                        std::vector<PointXYZC>& out) {
    if (data == nullptr || data_len < kClusterFrameHeaderSize) {
        return false;
    }

    double stamp = 0.0;
    std::uint32_t point_count = 0;
    std::memcpy(&stamp, data, sizeof(double));
    std::memcpy(&point_count, data + sizeof(double), sizeof(std::uint32_t));

    if (!std::isfinite(stamp) || point_count > kMaxPointCount) {
        return false;
    }
    const std::size_t expected =
        kClusterFrameHeaderSize + static_cast<std::size_t>(point_count) * kClusterFramePointSize;
    if (data_len != expected) {
        return false;
    }

    std::vector<PointXYZC> points(point_count);
    for (std::uint32_t i = 0; i < point_count; ++i) {
        const char* cursor = data + kClusterFrameHeaderSize +
                             static_cast<std::size_t>(i) * kClusterFramePointSize;
        std::memcpy(&points[i].x, cursor + 0 * sizeof(float), sizeof(float));
        std::memcpy(&points[i].y, cursor + 1 * sizeof(float), sizeof(float));
        std::memcpy(&points[i].z, cursor + 2 * sizeof(float), sizeof(float));
        std::memcpy(&points[i].cluster, cursor + 3 * sizeof(float), sizeof(float));
    }

    timestamp = stamp;
    out = std::move(points);
    return true;
}

std::vector<char> encodeClusterFrame(double timestamp, const std::vector<PointXYZC>& points) {
    std::vector<char> data(kClusterFrameHeaderSize + points.size() * kClusterFramePointSize);
    const std::uint32_t point_count = static_cast<std::uint32_t>(points.size());
    std::memcpy(data.data(), &timestamp, sizeof(double));
    std::memcpy(data.data() + sizeof(double), &point_count, sizeof(std::uint32_t));
    for (std::size_t i = 0; i < points.size(); ++i) {
        char* cursor = data.data() + kClusterFrameHeaderSize + i * kClusterFramePointSize;
        std::memcpy(cursor + 0 * sizeof(float), &points[i].x, sizeof(float));
        std::memcpy(cursor + 1 * sizeof(float), &points[i].y, sizeof(float));
        std::memcpy(cursor + 2 * sizeof(float), &points[i].z, sizeof(float));
        std::memcpy(cursor + 3 * sizeof(float), &points[i].cluster, sizeof(float));
    }
    return data;
}

bool loadClusterText(std::istream& input, std::vector<PointXYZC>& out, std::string& error) {
    std::vector<PointXYZC> points;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }

        std::istringstream parser(line);
        PointXYZC point;
        if (!(parser >> point.x >> point.y >> point.z >> point.cluster)) {
            error = "line " + std::to_string(line_number) + ": expected 'x y z cluster'";
            return false;
        }
        points.push_back(point);
    }

    if (points.empty()) {
        error = "no points";
        return false;
    }
    out = std::move(points);
    return true;
}

}  // namespace obstacle_bbox
