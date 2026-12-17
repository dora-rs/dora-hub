// PCL 兼容层：pcl::PointCloud 的最小实现。
//
// 本机（Windows，无 MSVC）没有可用的 PCL 二进制包，而 Patchwork++ 核心只用到 PCL 的
// 点类型容器与一个均值/协方差计算函数。这里按 PCL 1.10 的同名类型提供同样的接口，
// 保证 include/patchworkpp 下的核心头文件一行都不用改。
//
// 不要把本目录当成 PCL 的替代品：真实 PCL 可以通过把它们从 include 路径里移除来使用。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pcl {

struct PCLHeader {
    std::uint32_t seq = 0;
    std::uint64_t stamp = 0;
    std::string frame_id;
};

template <typename PointT>
class PointCloud {
public:
    using PointType = PointT;
    using Ptr = std::shared_ptr<PointCloud<PointT>>;
    using ConstPtr = std::shared_ptr<const PointCloud<PointT>>;
    using VectorType = std::vector<PointT>;
    using iterator = typename VectorType::iterator;
    using const_iterator = typename VectorType::const_iterator;

    PCLHeader header;
    std::uint32_t width = 0;
    std::uint32_t height = 1;
    bool is_dense = true;
    VectorType points;

    std::size_t size() const { return points.size(); }
    bool empty() const { return points.empty(); }
    void clear() { points.clear(); }
    void reserve(std::size_t count) { points.reserve(count); }
    void resize(std::size_t count) { points.resize(count); }
    void push_back(const PointT& point) { points.push_back(point); }
    void emplace_back(const PointT& point) { points.push_back(point); }

    PointT& operator[](std::size_t index) { return points[index]; }
    const PointT& operator[](std::size_t index) const { return points[index]; }

    iterator begin() { return points.begin(); }
    iterator end() { return points.end(); }
    const_iterator begin() const { return points.begin(); }
    const_iterator end() const { return points.end(); }

    PointCloud& operator+=(const PointCloud& other) {
        points.insert(points.end(), other.points.begin(), other.points.end());
        return *this;
    }

    PointCloud& operator+=(const PointT& point) {
        points.push_back(point);
        return *this;
    }
};

}  // namespace pcl
