#include <chrono>
#include <cstddef>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

extern "C" {
#include "node_api.h"
}

#include "point_cloud_filter/pipeline.hpp"
#include "point_cloud_filter/pointcloud_codec.hpp"
#include "point_cloud_filter/stats_json.hpp"

namespace {

constexpr const char* kPointCloudTopic = "pointcloud";
constexpr const char* kFilteredTopic = "filtered_pointcloud";
constexpr const char* kStatsTopic = "filter_stats";

constexpr const char* kNodeVersion = "1.0.0";

/// 从 JSON 配置装载滤波参数。缺省键沿用 `FilterConfig` 的默认值，
/// 默认值来自 autoware pointcloud_preprocessor 的三个滤波节点。
bool loadConfig(const std::string& path, point_cloud_filter::FilterConfig& config) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "[point_cloud_filter] Cannot open configuration " << path << std::endl;
        return false;
    }

    try {
        nlohmann::json json_config;
        file >> json_config;

        config.frame_id = json_config.value("frame_id", config.frame_id);

        if (json_config.contains("temporal")) {
            const nlohmann::json& node = json_config.at("temporal");
            config.temporal.enabled = node.value("enabled", config.temporal.enabled);
            config.temporal.max_rate_hz = node.value("max_rate_hz", config.temporal.max_rate_hz);
            config.temporal.max_stamp_gap_s =
                node.value("max_stamp_gap_s", config.temporal.max_stamp_gap_s);
        }

        if (json_config.contains("crop_box")) {
            const nlohmann::json& node = json_config.at("crop_box");
            config.crop_box.enabled = node.value("enabled", config.crop_box.enabled);
            config.crop_box.min_x = node.value("min_x", config.crop_box.min_x);
            config.crop_box.min_y = node.value("min_y", config.crop_box.min_y);
            config.crop_box.min_z = node.value("min_z", config.crop_box.min_z);
            config.crop_box.max_x = node.value("max_x", config.crop_box.max_x);
            config.crop_box.max_y = node.value("max_y", config.crop_box.max_y);
            config.crop_box.max_z = node.value("max_z", config.crop_box.max_z);
            config.crop_box.negative = node.value("negative", config.crop_box.negative);
        }

        if (json_config.contains("ring_outlier")) {
            const nlohmann::json& node = json_config.at("ring_outlier");
            config.ring_outlier.enabled = node.value("enabled", config.ring_outlier.enabled);
            config.ring_outlier.elevation_min_deg =
                node.value("elevation_min_deg", config.ring_outlier.elevation_min_deg);
            config.ring_outlier.elevation_max_deg =
                node.value("elevation_max_deg", config.ring_outlier.elevation_max_deg);
            config.ring_outlier.elevation_resolution_deg =
                node.value("elevation_resolution_deg",
                           config.ring_outlier.elevation_resolution_deg);
            config.ring_outlier.max_rings = node.value("max_rings", config.ring_outlier.max_rings);
            config.ring_outlier.azimuth_gap_deg =
                node.value("azimuth_gap_deg", config.ring_outlier.azimuth_gap_deg);
            config.ring_outlier.distance_ratio =
                node.value("distance_ratio", config.ring_outlier.distance_ratio);
            config.ring_outlier.depth_criterion =
                node.value("depth_criterion", config.ring_outlier.depth_criterion);
            config.ring_outlier.min_segment_points =
                node.value("min_segment_points", config.ring_outlier.min_segment_points);
        }

        if (json_config.contains("voxel_grid")) {
            const nlohmann::json& node = json_config.at("voxel_grid");
            config.voxel_grid.enabled = node.value("enabled", config.voxel_grid.enabled);
            config.voxel_grid.leaf_size_x =
                node.value("leaf_size_x", config.voxel_grid.leaf_size_x);
            config.voxel_grid.leaf_size_y =
                node.value("leaf_size_y", config.voxel_grid.leaf_size_y);
            config.voxel_grid.leaf_size_z =
                node.value("leaf_size_z", config.voxel_grid.leaf_size_z);
        }

        if (json_config.contains("max_points")) {
            const nlohmann::json& node = json_config.at("max_points");
            config.max_points.enabled = node.value("enabled", config.max_points.enabled);
            config.max_points.max_points =
                node.value("max_points", config.max_points.max_points);
        }
    } catch (const std::exception& error) {
        std::cerr << "[point_cloud_filter] Invalid configuration: " << error.what()
                  << std::endl;
        return false;
    }

    std::string validation_error;
    if (!point_cloud_filter::validateConfig(config, validation_error)) {
        std::cerr << "[point_cloud_filter] Invalid configuration: " << validation_error
                  << std::endl;
        return false;
    }
    return true;
}

class PointCloudFilterNode {
public:
    PointCloudFilterNode(void* dora_context, point_cloud_filter::FilterConfig config)
        : dora_context_(dora_context),
          pipeline_(std::move(config)),
          frame_id_(pipeline_.config().frame_id) {}

    void run() {
        while (true) {
            void* event = dora_next_event(dora_context_);
            if (event == nullptr) {
                std::cerr << "[point_cloud_filter] Unexpected end of dora events" << std::endl;
                break;
            }

            const DoraEventType event_type = read_dora_event_type(event);
            if (event_type == DoraEventType_Input) {
                char* id = nullptr;
                std::size_t id_len = 0;
                char* data = nullptr;
                std::size_t data_len = 0;
                read_dora_input_id(event, &id, &id_len);
                read_dora_input_data(event, &data, &data_len);
                const std::string topic(id, id_len);
                if (topic == kPointCloudTopic) {
                    handlePointCloud(data, data_len);
                }
            } else if (event_type == DoraEventType_Stop) {
                std::cout << "[point_cloud_filter] Received stop event" << std::endl;
                free_dora_event(event);
                break;
            }
            free_dora_event(event);
        }

        const point_cloud_filter::CumulativeStats& cumulative = pipeline_.cumulative();
        std::cout << "[point_cloud_filter] Summary frames=" << cumulative.frames
                  << " accepted=" << cumulative.accepted_frames
                  << " dropped_frames=" << cumulative.dropped_frames
                  << " input_points=" << cumulative.input
                  << " kept_points=" << cumulative.kept << std::endl;
    }

private:
    void handlePointCloud(const char* data, std::size_t data_len) {
        using clock = std::chrono::steady_clock;
        const auto started = clock::now();

        point_cloud_filter::PointCloudFrame frame;
        frame.header.frame_id = frame_id_;
        if (!point_cloud_filter::decodeXyzi(data, data_len, frame)) {
            std::cerr << "[point_cloud_filter] Invalid point cloud frame, dropped"
                      << std::endl;
            return;
        }

        const point_cloud_filter::FrameResult result = pipeline_.process(frame);
        const point_cloud_filter::CloudHeader header{frame_id_, frame.header.timestamp};

        // 滤波后点云：每帧都发布（时域门控丢帧时为空帧），下游可据点数判断有效性。
        const point_cloud_filter::PointCloudFrame filtered_frame{header, result.points};
        const std::vector<char> filtered_data =
            point_cloud_filter::encodeXyzi(filtered_frame);
        if (dora_send_output(dora_context_, kFilteredTopic, std::strlen(kFilteredTopic),
                             filtered_data.data(), filtered_data.size()) != 0) {
            std::cerr << "[point_cloud_filter] Failed to publish " << kFilteredTopic
                      << std::endl;
        }

        const double processing_ms =
            std::chrono::duration<double, std::milli>(clock::now() - started).count();
        const std::string stats = point_cloud_filter::filterStatsToJson(
            header, pipeline_.cumulative().frames, result, processing_ms,
            pipeline_.cumulative());
        if (dora_send_output(dora_context_, kStatsTopic, std::strlen(kStatsTopic),
                             stats.data(), stats.size()) != 0) {
            std::cerr << "[point_cloud_filter] Failed to publish " << kStatsTopic << std::endl;
        }

        std::cout << "[point_cloud_filter] timestamp=" << frame.header.timestamp
                  << " accepted=" << (result.accepted ? 1 : 0)
                  << " input=" << result.input_count << " kept=" << result.kept_count
                  << " dropped=" << (result.input_count - result.kept_count) << " (";
        for (std::size_t i = 0; i < result.stages.size(); ++i) {
            if (i != 0) {
                std::cout << ", ";
            }
            std::cout << result.stages[i].name << " -" << result.stages[i].dropped();
        }
        std::cout << ") filter_ms=" << result.filter_ms
                  << " processing_ms=" << processing_ms << std::endl;
    }

    void* dora_context_;
    point_cloud_filter::FilterPipeline pipeline_;
    std::string frame_id_;
};

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "../config/point_cloud_filter.json";
    if (argc > 1) {
        config_path = argv[1];
    }

    point_cloud_filter::FilterConfig config;
    if (!loadConfig(config_path, config)) {
        return 1;
    }

    void* dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[point_cloud_filter] Failed to initialize dora context" << std::endl;
        return 1;
    }

    std::cout << "[point_cloud_filter] Ready, node_version=" << kNodeVersion
              << ", stats_schema=" << point_cloud_filter::kFilterStatsSchemaVersion
              << ", frame_id=" << config.frame_id
              << ", temporal=" << (config.temporal.enabled ? "on" : "off")
              << " crop_box=" << (config.crop_box.enabled ? "on" : "off")
              << " ring_outlier=" << (config.ring_outlier.enabled ? "on" : "off")
              << " voxel_grid=" << (config.voxel_grid.enabled ? "on" : "off")
              << " max_points=" << (config.max_points.enabled ? "on" : "off") << std::endl;

    try {
        PointCloudFilterNode node(dora_context, config);
        node.run();
    } catch (const std::exception& error) {
        std::cerr << "[point_cloud_filter] " << error.what() << std::endl;
        free_dora_context(dora_context);
        return 1;
    }
    free_dora_context(dora_context);
    return 0;
}
