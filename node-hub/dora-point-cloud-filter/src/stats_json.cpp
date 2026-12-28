#include "point_cloud_filter/stats_json.hpp"

#include <nlohmann/json.hpp>

#include <vector>

namespace point_cloud_filter {

namespace {

nlohmann::json droppedByStage(const std::vector<StageStat>& stages) {
    nlohmann::json dropped = nlohmann::json::object();
    for (const StageStat& stage : stages) {
        dropped[stage.name] = stage.dropped();
    }
    return dropped;
}

nlohmann::json stageArray(const std::vector<StageStat>& stages) {
    nlohmann::json array = nlohmann::json::array();
    for (const StageStat& stage : stages) {
        array.push_back({{"name", stage.name},
                         {"in", stage.in},
                         {"out", stage.out},
                         {"dropped", stage.dropped()}});
    }
    return array;
}

}  // namespace

std::string filterStatsToJson(const CloudHeader& header, std::size_t frame_index,
                              const FrameResult& result, double processing_ms,
                              const CumulativeStats& cumulative) {
    nlohmann::json stats;
    stats["version"] = kFilterStatsSchemaVersion;
    stats["header"] = {{"frame_id", header.frame_id}, {"timestamp", header.timestamp}};
    stats["frame"] = {{"index", frame_index}, {"accepted", result.accepted}};

    stats["counts"] = {
        {"input", result.input_count},
        {"kept", result.kept_count},
        {"dropped", result.input_count - result.kept_count},
        {"dropped_by_stage", droppedByStage(result.stages)},
        {"stages", stageArray(result.stages)},
    };

    stats["cumulative"] = {
        {"frames", cumulative.frames},
        {"accepted_frames", cumulative.accepted_frames},
        {"dropped_frames", cumulative.dropped_frames},
        {"input", cumulative.input},
        {"kept", cumulative.kept},
        {"dropped", cumulative.input - cumulative.kept},
        {"dropped_by_stage", droppedByStage(cumulative.stages)},
    };

    stats["latency_ms"] = {{"filter", result.filter_ms}, {"processing", processing_ms}};
    return stats.dump();
}

}  // namespace point_cloud_filter
