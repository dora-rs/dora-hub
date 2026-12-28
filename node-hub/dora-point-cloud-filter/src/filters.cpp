#include "point_cloud_filter/filters.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace point_cloud_filter {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;

// 体素坐标 → 21 bit/轴的键：足以覆盖 ±2^20 个体素（0.5 m 叶大小时约 ±524 km）。
std::uint64_t axisCode(std::int64_t index) {
    constexpr std::int64_t kAxisOffset = 1 << 20;
    constexpr std::int64_t kAxisMax = (1 << 21) - 1;

    std::int64_t code = index + kAxisOffset;
    if (code < 0) {
        code = 0;
    } else if (code > kAxisMax) {
        code = kAxisMax;
    }
    return static_cast<std::uint64_t>(code);
}

}  // namespace

bool validateConfig(const FilterConfig& config, std::string& error) {
    if (config.temporal.max_rate_hz < 0.0) {
        error = "temporal.max_rate_hz must be >= 0 (0 = unlimited)";
        return false;
    }
    if (config.temporal.max_stamp_gap_s < 0.0) {
        error = "temporal.max_stamp_gap_s must be >= 0 (0 = never resync)";
        return false;
    }
    if (config.crop_box.min_x >= config.crop_box.max_x ||
        config.crop_box.min_y >= config.crop_box.max_y ||
        config.crop_box.min_z >= config.crop_box.max_z) {
        error = "crop_box requires min < max on every axis";
        return false;
    }
    if (!(config.ring_outlier.elevation_resolution_deg > 0.0F)) {
        error = "ring_outlier.elevation_resolution_deg must be > 0";
        return false;
    }
    if (!(config.ring_outlier.elevation_max_deg > config.ring_outlier.elevation_min_deg)) {
        error = "ring_outlier requires elevation_min_deg < elevation_max_deg";
        return false;
    }
    if (config.ring_outlier.max_rings == 0 || config.ring_outlier.max_rings > 4096) {
        error = "ring_outlier.max_rings must be in [1, 4096]";
        return false;
    }
    if (!(config.ring_outlier.azimuth_gap_deg > 0.0F) ||
        config.ring_outlier.azimuth_gap_deg > 180.0F) {
        error = "ring_outlier.azimuth_gap_deg must be in (0, 180]";
        return false;
    }
    if (!(config.ring_outlier.distance_ratio >= 1.0F)) {
        error = "ring_outlier.distance_ratio must be >= 1";
        return false;
    }
    if (config.ring_outlier.min_segment_points == 0) {
        error = "ring_outlier.min_segment_points must be >= 1";
        return false;
    }
    if (config.ring_outlier.depth_criterion != "range" &&
        config.ring_outlier.depth_criterion != "z") {
        error = "ring_outlier.depth_criterion must be \"range\" or \"z\"";
        return false;
    }
    if (!(config.voxel_grid.leaf_size_x > 0.0F) || !(config.voxel_grid.leaf_size_y > 0.0F) ||
        !(config.voxel_grid.leaf_size_z > 0.0F)) {
        error = "voxel_grid leaf sizes must be > 0";
        return false;
    }
    if (config.max_points.max_points == 0) {
        error = "max_points.max_points must be >= 1";
        return false;
    }
    return true;
}

bool TemporalGate::accept(double timestamp) {
    if (!config_.enabled) {
        return true;
    }

    bool accepted = true;
    if (has_last_) {
        const double delta = timestamp - last_accepted_stamp_;
        if (delta < 0.0) {
            // 时间戳回退（换数据源 / 回放复位）：旧计时作废，本帧一定接受。
            ++resyncs_;
        } else if (config_.max_stamp_gap_s > 0.0 && delta > config_.max_stamp_gap_s) {
            // 断流超过阈值：同样按新序列处理，避免用很久以前的帧卡住当前帧。
            ++resyncs_;
        } else if (config_.max_rate_hz > 0.0 && delta < 1.0 / config_.max_rate_hz) {
            // 距离上一帧被接受的帧太近：本帧整帧丢弃，且不推进计时。
            accepted = false;
        }
    }

    if (accepted) {
        last_accepted_stamp_ = timestamp;
        has_last_ = true;
    } else {
        ++dropped_frames_;
    }
    return accepted;
}

void applyCropBox(const CropBoxConfig& config, const std::vector<PointXYZI>& in,
                  std::vector<PointXYZI>& out) {
    out.clear();
    out.reserve(in.size());
    for (const PointXYZI& point : in) {
        const bool inside = config.min_x < point.x && point.x < config.max_x &&
                            config.min_y < point.y && point.y < config.max_y &&
                            config.min_z < point.z && point.z < config.max_z;
        const bool outside = point.x < config.min_x || point.x > config.max_x ||
                             point.y < config.min_y || point.y > config.max_y ||
                             point.z < config.min_z || point.z > config.max_z;
        const bool keep = config.negative ? outside : inside;
        if (keep) {
            out.push_back(point);
        }
    }
}

void applyRingOutlier(const RingOutlierConfig& config, const std::vector<PointXYZI>& in,
                      std::vector<PointXYZI>& out) {
    out.clear();
    if (in.empty()) {
        return;
    }

    struct RingEntry {
        double azimuth{0.0};
        std::size_t index{0};
    };

    const std::size_t ring_count = config.max_rings;
    std::vector<std::vector<RingEntry>> rings(ring_count);
    // keep[i] = 1 表示该点已判定保留（含“无从判断、原样保留”的点）。
    std::vector<char> keep(in.size(), 0);

    for (std::size_t i = 0; i < in.size(); ++i) {
        const PointXYZI& point = in[i];
        const double radius_xy = std::hypot(static_cast<double>(point.x),
                                            static_cast<double>(point.y));
        const double elevation_deg =
            std::atan2(static_cast<double>(point.z), radius_xy) * 180.0 / kPi;
        if (elevation_deg < static_cast<double>(config.elevation_min_deg) ||
            elevation_deg >= static_cast<double>(config.elevation_max_deg)) {
            // 俯仰角落在环覆盖范围外（例如正上方/正下方或异常点）：无从判断，原样保留。
            keep[i] = 1;
            continue;
        }
        std::size_t ring = static_cast<std::size_t>(
            (elevation_deg - static_cast<double>(config.elevation_min_deg)) /
            static_cast<double>(config.elevation_resolution_deg));
        if (ring >= ring_count) {
            ring = ring_count - 1;
        }
        double azimuth =
            std::atan2(static_cast<double>(point.y), static_cast<double>(point.x));
        if (azimuth < 0.0) {
            azimuth += 2.0 * kPi;
        }
        rings[ring].push_back(RingEntry{azimuth, i});
    }

    const double azimuth_gap_rad =
        static_cast<double>(config.azimuth_gap_deg) * kDegToRad;
    const double ratio = static_cast<double>(config.distance_ratio);
    const bool z_criterion = config.depth_criterion == "z";

    for (std::vector<RingEntry>& ring : rings) {
        if (ring.size() < config.min_segment_points) {
            // 整环点数连一段都凑不够：全部丢弃（环尾碎点）。
            continue;
        }
        std::sort(ring.begin(), ring.end(), [](const RingEntry& lhs, const RingEntry& rhs) {
            return lhs.azimuth < rhs.azimuth;
        });

        std::size_t segment_start = 0;
        for (std::size_t k = 1; k <= ring.size(); ++k) {
            bool split = false;
            if (k == ring.size()) {
                split = true;
            } else {
                const PointXYZI& previous = in[ring[k - 1].index];
                const PointXYZI& current = in[ring[k].index];
                const double azimuth_gap = ring[k].azimuth - ring[k - 1].azimuth;
                if (azimuth_gap > azimuth_gap_rad) {
                    split = true;
                } else if (z_criterion) {
                    const double z_min = std::min(previous.z, current.z);
                    const double z_max = std::max(previous.z, current.z);
                    split = !(z_max < z_min * ratio);
                } else {
                    const double range_previous = std::hypot(
                        static_cast<double>(previous.x), static_cast<double>(previous.y));
                    const double range_current = std::hypot(
                        static_cast<double>(current.x), static_cast<double>(current.y));
                    const double range_min = std::min(range_previous, range_current);
                    const double range_max = std::max(range_previous, range_current);
                    split = range_max > range_min * ratio;
                }
            }
            if (!split) {
                continue;
            }

            if (k - segment_start >= config.min_segment_points) {
                for (std::size_t t = segment_start; t < k; ++t) {
                    keep[ring[t].index] = 1;
                }
            }
            segment_start = k;
        }
    }

    out.reserve(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) {
        if (keep[i] != 0) {
            out.push_back(in[i]);
        }
    }
}

void applyVoxelGrid(const VoxelGridConfig& config, const std::vector<PointXYZI>& in,
                    std::vector<PointXYZI>& out) {
    out.clear();
    if (in.empty()) {
        return;
    }

    struct Accumulator {
        double sum_x{0.0};
        double sum_y{0.0};
        double sum_z{0.0};
        double sum_intensity{0.0};
        std::uint32_t count{0};
    };

    // 21 bit/轴：足以覆盖 ±2^20 个体素（0.5 m 叶大小时约 ±524 km）。
    const double leaf_x = static_cast<double>(config.leaf_size_x);
    const double leaf_y = static_cast<double>(config.leaf_size_y);
    const double leaf_z = static_cast<double>(config.leaf_size_z);

    std::vector<Accumulator> accumulators;
    accumulators.reserve(in.size());
    std::unordered_map<std::uint64_t, std::size_t> lookup;
    lookup.reserve(in.size());

    for (const PointXYZI& point : in) {
        const std::int64_t cell_x = static_cast<std::int64_t>(
            std::floor(static_cast<double>(point.x) / leaf_x));
        const std::int64_t cell_y = static_cast<std::int64_t>(
            std::floor(static_cast<double>(point.y) / leaf_y));
        const std::int64_t cell_z = static_cast<std::int64_t>(
            std::floor(static_cast<double>(point.z) / leaf_z));
        const std::uint64_t key =
            (axisCode(cell_x) << 42) | (axisCode(cell_y) << 21) | axisCode(cell_z);

        const auto inserted = lookup.emplace(key, accumulators.size());
        if (inserted.second) {
            accumulators.push_back(Accumulator{});
        }
        Accumulator& accumulator = accumulators[inserted.first->second];
        accumulator.sum_x += point.x;
        accumulator.sum_y += point.y;
        accumulator.sum_z += point.z;
        accumulator.sum_intensity += point.intensity;
        ++accumulator.count;
    }

    out.resize(accumulators.size());
    for (std::size_t i = 0; i < accumulators.size(); ++i) {
        const Accumulator& accumulator = accumulators[i];
        const double inverse = 1.0 / static_cast<double>(accumulator.count);
        out[i].x = static_cast<float>(accumulator.sum_x * inverse);
        out[i].y = static_cast<float>(accumulator.sum_y * inverse);
        out[i].z = static_cast<float>(accumulator.sum_z * inverse);
        out[i].intensity = static_cast<float>(accumulator.sum_intensity * inverse);
    }
}

void applyMaxPoints(const MaxPointsConfig& config, const std::vector<PointXYZI>& in,
                    std::vector<PointXYZI>& out) {
    if (in.size() <= config.max_points) {
        out = in;
        return;
    }

    out.resize(config.max_points);
    const double step = static_cast<double>(in.size()) /
                        static_cast<double>(config.max_points);
    for (std::size_t i = 0; i < config.max_points; ++i) {
        const std::size_t index = static_cast<std::size_t>(static_cast<double>(i) * step);
        out[i] = in[index];
    }
}

}  // namespace point_cloud_filter
