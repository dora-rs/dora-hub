#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "point_cloud_filter/types.hpp"

namespace point_cloud_filter {

/// 一次滤波阶段的点数账目：in - out == dropped。
/// 各阶段的名字是固定常量，统计 JSON 与验收断言都按名字查找。
inline constexpr const char* kStageTemporal = "temporal";
inline constexpr const char* kStageCropBox = "crop_box";
inline constexpr const char* kStageRingOutlier = "ring_outlier";
inline constexpr const char* kStageVoxelGrid = "voxel_grid";
inline constexpr const char* kStageMaxPoints = "max_points";

struct StageStat {
    std::string name;
    std::size_t in{0};
    std::size_t out{0};

    std::size_t dropped() const { return in - out; }
};

/// 时域（帧级）门控：
/// - `max_rate_hz` > 0 时，距离上一帧被接受的帧不足 1/max_rate_hz 秒的帧整帧丢弃；
/// - `max_stamp_gap_s` > 0 时，间隔超过该值视为断流，重置计时（新序列第一帧必然接受）；
/// - 时间戳回退（非单调）同样视为新序列，重置计时。
/// `max_rate_hz` = 0 表示不限帧率，此时该阶段只做单调性/断流检测。
struct TemporalConfig {
    bool enabled{true};
    double max_rate_hz{0.0};
    double max_stamp_gap_s{0.5};
};

/// 空域裁剪盒。判据与 autoware pointcloud_preprocessor 的 crop_box 一致：
/// - `negative` = false：保留 min < v < max 的点（严格不等式，边界上的点会被丢弃）；
/// - `negative` = true ：保留任一方向落在盒外的点（同样是严格不等式，边界点两种模式都丢）。
struct CropBoxConfig {
    bool enabled{true};
    float min_x{-50.0F};
    float min_y{-50.0F};
    float min_z{-3.0F};
    float max_x{50.0F};
    float max_y{50.0F};
    float max_z{5.0F};
    bool negative{false};
};

/// 环形离群点去除（autoware ring_outlier_filter 的语义）：
/// 同一激光环上按方位角切段，段内点数不足 `min_segment_points` 的整段丢弃。
/// 环号与方位角由 xyz 反推（dora 的 XYZI 帧没有 ring/azimuth 通道）：
/// 环号 = 俯仰角量化，方位角 = atan2(y, x)。
/// 切段判据：
/// - 相邻点方位角间隔 > `azimuth_gap_deg`；
/// - 相邻点深度突变：`depth_criterion = "range"` 时用径向距离比值，
///   `"z"` 时复刻上游的 z 比值判据（`max(z1,z2) >= min(z1,z2) * ratio`）。
struct RingOutlierConfig {
    bool enabled{true};
    float elevation_min_deg{-25.0F};
    float elevation_max_deg{15.0F};
    float elevation_resolution_deg{0.4F};
    std::size_t max_rings{128};
    float azimuth_gap_deg{1.0F};
    float distance_ratio{1.1F};
    std::string depth_criterion{"range"};
    std::size_t min_segment_points{2};
};

/// 体素降采样（PCL VoxelGrid 语义）：每个体素输出一个点，
/// xyz 取体素内均值，intensity 取体素内均值（与 PCL 一致）。
struct VoxelGridConfig {
    bool enabled{true};
    float leaf_size_x{0.5F};
    float leaf_size_y{0.5F};
    float leaf_size_z{0.2F};
};

/// 点数上限（上游 randomFilter 的确定性替代）：超过上限时按等间隔抽稀，
/// 顺序与原顺序一致，保证同一输入得到同一输出。
struct MaxPointsConfig {
    bool enabled{true};
    std::size_t max_points{5000};
};

struct FilterConfig {
    std::string frame_id{"lidar"};
    TemporalConfig temporal;
    CropBoxConfig crop_box;
    RingOutlierConfig ring_outlier;
    VoxelGridConfig voxel_grid;
    MaxPointsConfig max_points;
};

/// 校验配置合法性；非法时返回 false 并写入可读原因。
bool validateConfig(const FilterConfig& config, std::string& error);

void applyCropBox(const CropBoxConfig& config, const std::vector<PointXYZI>& in,
                  std::vector<PointXYZI>& out);

void applyRingOutlier(const RingOutlierConfig& config, const std::vector<PointXYZI>& in,
                      std::vector<PointXYZI>& out);

void applyVoxelGrid(const VoxelGridConfig& config, const std::vector<PointXYZI>& in,
                    std::vector<PointXYZI>& out);

void applyMaxPoints(const MaxPointsConfig& config, const std::vector<PointXYZI>& in,
                    std::vector<PointXYZI>& out);

/// 帧级时域门控。有状态，一帧调用一次 accept()。
class TemporalGate {
public:
    explicit TemporalGate(const TemporalConfig& config) : config_(config) {}

    /// 返回 true 表示本帧参与后续空域滤波，false 表示整帧丢弃。
    bool accept(double timestamp);

    std::size_t droppedFrames() const { return dropped_frames_; }
    std::size_t resyncs() const { return resyncs_; }

private:
    TemporalConfig config_;
    bool has_last_{false};
    double last_accepted_stamp_{0.0};
    std::size_t dropped_frames_{0};
    std::size_t resyncs_{0};
};

}  // namespace point_cloud_filter
