#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "point_cloud_filter/filters.hpp"
#include "point_cloud_filter/types.hpp"

namespace point_cloud_filter {

/// 一帧的滤波结果与逐阶段点数账目。
struct FrameResult {
    std::vector<PointXYZI> points;
    std::vector<StageStat> stages;
    std::size_t input_count{0};
    std::size_t kept_count{0};
    bool accepted{true};  ///< 时域门控是否放行本帧
    double filter_ms{0.0};
};

/// 从节点启动以来的累计账目，随每帧统计一起发出，便于在线监控。
struct CumulativeStats {
    std::size_t frames{0};
    std::size_t accepted_frames{0};
    std::size_t dropped_frames{0};
    std::size_t input{0};
    std::size_t kept{0};
    std::vector<StageStat> stages;
};

/// 滤波流水线：时域门控 → 空域裁剪 → 环形去离群 → 体素降采样 → 点数上限。
/// 每个阶段各自记账，任意一帧都满足 input - kept == 各阶段 dropped 之和。
class FilterPipeline {
public:
    explicit FilterPipeline(FilterConfig config);

    const FilterConfig& config() const { return config_; }
    const CumulativeStats& cumulative() const { return cumulative_; }

    FrameResult process(const PointCloudFrame& frame);

private:
    void accumulate(const FrameResult& result);

    FilterConfig config_;
    TemporalGate temporal_;
    CumulativeStats cumulative_;
};

}  // namespace point_cloud_filter
