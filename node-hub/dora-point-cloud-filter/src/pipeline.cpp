#include "point_cloud_filter/pipeline.hpp"

#include <chrono>
#include <functional>
#include <utility>
#include <vector>

namespace point_cloud_filter {

FilterPipeline::FilterPipeline(FilterConfig config)
    : config_(std::move(config)), temporal_(config_.temporal) {}

FrameResult FilterPipeline::process(const PointCloudFrame& frame) {
    const auto started = std::chrono::steady_clock::now();

    FrameResult result;
    result.input_count = frame.points.size();

    // ── 时域（帧级）门控 ──────────────────────────────────────
    result.accepted = temporal_.accept(frame.header.timestamp);
    if (!result.accepted) {
        // 整帧丢弃：只记时域一段，后续空域阶段都不执行。
        result.stages.push_back(StageStat{kStageTemporal, result.input_count, 0});
        result.kept_count = 0;
        result.filter_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - started)
                               .count();
        accumulate(result);
        return result;
    }

    result.stages.push_back(
        StageStat{kStageTemporal, result.input_count, result.input_count});

    // ── 空域阶段 ────────────────────────────────────────────
    // cur 指向当前阶段的输入；stage_input / stage_output 交替复用，避免每帧重复分配。
    const std::vector<PointXYZI>* cur = &frame.points;
    std::vector<PointXYZI> stage_input;
    std::vector<PointXYZI> stage_output;
    bool any_stage = false;

    auto apply = [&](const char* name, bool enabled,
                     const std::function<void(const std::vector<PointXYZI>&,
                                              std::vector<PointXYZI>&)>& stage) {
        if (!enabled) {
            return;
        }
        stage(*cur, stage_output);
        result.stages.push_back(StageStat{name, cur->size(), stage_output.size()});
        stage_input.swap(stage_output);
        cur = &stage_input;
        any_stage = true;
    };

    apply(kStageCropBox, config_.crop_box.enabled,
          [this](const std::vector<PointXYZI>& in, std::vector<PointXYZI>& out) {
              applyCropBox(config_.crop_box, in, out);
          });
    apply(kStageRingOutlier, config_.ring_outlier.enabled,
          [this](const std::vector<PointXYZI>& in, std::vector<PointXYZI>& out) {
              applyRingOutlier(config_.ring_outlier, in, out);
          });
    apply(kStageVoxelGrid, config_.voxel_grid.enabled,
          [this](const std::vector<PointXYZI>& in, std::vector<PointXYZI>& out) {
              applyVoxelGrid(config_.voxel_grid, in, out);
          });
    apply(kStageMaxPoints, config_.max_points.enabled,
          [this](const std::vector<PointXYZI>& in, std::vector<PointXYZI>& out) {
              applyMaxPoints(config_.max_points, in, out);
          });

    if (any_stage) {
        result.points = std::move(stage_input);
    } else {
        result.points = frame.points;
    }
    result.kept_count = result.points.size();
    result.filter_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - started)
                           .count();

    accumulate(result);
    return result;
}

void FilterPipeline::accumulate(const FrameResult& result) {
    ++cumulative_.frames;
    if (result.accepted) {
        ++cumulative_.accepted_frames;
    } else {
        ++cumulative_.dropped_frames;
    }
    cumulative_.input += result.input_count;
    cumulative_.kept += result.kept_count;

    for (const StageStat& stat : result.stages) {
        bool merged = false;
        for (StageStat& accumulated : cumulative_.stages) {
            if (accumulated.name == stat.name) {
                accumulated.in += stat.in;
                accumulated.out += stat.out;
                merged = true;
                break;
            }
        }
        if (!merged) {
            cumulative_.stages.push_back(stat);
        }
    }
}

}  // namespace point_cloud_filter
