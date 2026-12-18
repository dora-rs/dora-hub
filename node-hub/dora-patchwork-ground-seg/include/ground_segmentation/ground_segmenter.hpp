#pragma once

#include <memory>
#include <string>

#include "ground_segmentation/types.hpp"

namespace ground_segmentation {

/// Patchwork++ 的可调参数。
///
/// 默认值与 patchworkpp 构造函数里的硬编码值逐项一致（见 include/patchworkpp/
/// patchworkpp.hpp 的 Config 注释），因此不写配置时行为与上游实现相同。
/// min_range / max_range 决定 CZM 分区分环几何，属于核心参数，不在这里开放。
struct SegmenterConfig {
    std::string frame_id{"lidar"};
    bool verbose{false};
    double sensor_height{1.723};
    int num_iter{3};
    int num_lpr{20};
    int num_min_pts{10};
    double th_seeds{0.3};
    double th_dist{0.125};
    double th_seeds_v{0.25};
    double th_dist_v{0.0};
    double uprightness_thr{0.707};
    double adaptive_seed_selection_margin{-1.2};
    double RNR_ver_angle_thr{15.0};
    double RNR_intensity_thr{0.2};
    bool enable_RNR{true};
    bool enable_RVPF{true};
    bool enable_TGR{true};
};

/// Patchwork++ 地面分割的 dora 侧封装：只负责 dora 点类型 <-> PCL 点类型转换与计时，
/// 分割逻辑全部在 include/patchworkpp 的原始实现里。
class GroundSegmenter {
public:
    explicit GroundSegmenter(const SegmenterConfig &config);
    ~GroundSegmenter();

    GroundSegmenter(const GroundSegmenter &) = delete;
    GroundSegmenter &operator=(const GroundSegmenter &) = delete;

    /// 分割一帧点云；ground + nonground 覆盖输入的所有点。
    SegmentationResult process(const PointCloudFrame &frame);

    const SegmenterConfig &config() const { return config_; }

private:
    struct Impl;

    SegmenterConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ground_segmentation
