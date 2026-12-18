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

#include "obstacle_bbox/cluster_frame.hpp"
#include "obstacle_bbox/obstacle_json.hpp"
#include "obstacle_bbox/pipeline.hpp"

namespace {

constexpr const char* kInputTopic = "clustered_pointcloud";
constexpr const char* kObstacleTopic = "ObstacleList";
constexpr const char* kInfoTopic = "obstacle_bbox_info";
constexpr const char* kNodeVersion = "1.0.0";

bool loadConfig(const std::string& path, obstacle_bbox::BboxConfig& config) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "[obstacle_bbox] Cannot open configuration " << path << std::endl;
        return false;
    }

    try {
        nlohmann::json json_config;
        file >> json_config;

        config.frame_id = json_config.value("frame_id", config.frame_id);
        config.min_cluster_points =
            json_config.value("min_cluster_points", config.min_cluster_points);
        config.max_obstacles = json_config.value("max_obstacles", config.max_obstacles);
        config.max_range = json_config.value("max_range", config.max_range);
        config.min_length = json_config.value("min_length", config.min_length);
        config.min_width = json_config.value("min_width", config.min_width);
        config.min_height = json_config.value("min_height", config.min_height);
        config.max_length = json_config.value("max_length", config.max_length);
        config.max_width = json_config.value("max_width", config.max_width);
        config.max_height = json_config.value("max_height", config.max_height);
        config.min_thickness = json_config.value("min_thickness", config.min_thickness);
        config.full_points = json_config.value("full_points", config.full_points);
        config.voxel_size = json_config.value("voxel_size", config.voxel_size);
        config.truncated_range_margin =
            json_config.value("truncated_range_margin", config.truncated_range_margin);
    } catch (const std::exception& error) {
        std::cerr << "[obstacle_bbox] Invalid configuration: " << error.what() << std::endl;
        return false;
    }

    if (config.frame_id.empty() || config.min_cluster_points == 0 || config.max_obstacles == 0 ||
        config.max_range <= 0.0F || config.voxel_size <= 0.0F || config.full_points == 0 ||
        config.min_length <= 0.0F || config.min_width <= 0.0F || config.min_height <= 0.0F ||
        config.min_thickness <= 0.0F ||
        config.min_length > config.max_length || config.min_width > config.max_width ||
        config.min_height > config.max_height || config.truncated_range_margin < 0.0F) {
        std::cerr << "[obstacle_bbox] Config out of range (frame_id non-empty, thresholds > 0, "
                     "min <= max, margin >= 0)"
                  << std::endl;
        return false;
    }
    return true;
}

double elapsedMilliseconds(const std::chrono::steady_clock::time_point& start) {
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

class ObstacleBboxNode {
public:
    ObstacleBboxNode(void* dora_context, obstacle_bbox::BboxConfig config)
        : dora_context_(dora_context), pipeline_(std::move(config)) {}

    void run() {
        while (true) {
            void* event = dora_next_event(dora_context_);
            if (event == nullptr) {
                std::cerr << "[obstacle_bbox] Unexpected end of dora events" << std::endl;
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
                if (topic == kInputTopic) {
                    handleClusters(data, data_len);
                }
            } else if (event_type == DoraEventType_Stop) {
                std::cout << "[obstacle_bbox] Received stop event" << std::endl;
                free_dora_event(event);
                break;
            }
            free_dora_event(event);
        }
    }

private:
    void handleClusters(const char* data, std::size_t data_len) {
        const auto start = std::chrono::steady_clock::now();

        double timestamp = 0.0;
        std::vector<obstacle_bbox::PointXYZC> points;
        if (!obstacle_bbox::decodeClusterFrame(data, data_len, timestamp, points)) {
            std::cerr << "[obstacle_bbox] Invalid clustered point cloud frame" << std::endl;
            return;
        }

        obstacle_bbox::PipelineResult result = pipeline_.process(points, timestamp);
        const double total_ms = elapsedMilliseconds(start);

        // 与 euclidean_cluster 不同：障碍物列表每帧都发布（允许空列表），
        // 否则下游（DWA / 规划）无法区分「没有障碍」与「节点没工作」。
        const std::string obstacle_json = obstacle_bbox::obstacleListToJson(result.list);
        if (dora_send_output(dora_context_, kObstacleTopic, std::strlen(kObstacleTopic),
                             obstacle_json.data(), obstacle_json.size()) != 0) {
            std::cerr << "[obstacle_bbox] Failed to publish " << kObstacleTopic << std::endl;
        }

        const std::string info_json =
            obstacle_bbox::statsToJson(result.list.header, result.stats, total_ms);
        if (dora_send_output(dora_context_, kInfoTopic, std::strlen(kInfoTopic), info_json.data(),
                             info_json.size()) != 0) {
            std::cerr << "[obstacle_bbox] Failed to publish " << kInfoTopic << std::endl;
        }

        std::cout << "[obstacle_bbox] timestamp=" << timestamp
                  << " input_points=" << result.stats.input_points
                  << " clusters=" << result.stats.clusters
                  << " obstacles=" << result.stats.obstacles << " obb_ms=" << result.stats.obb_ms
                  << " total_ms=" << total_ms << std::endl;
    }

    void* dora_context_;
    obstacle_bbox::ObstacleBboxPipeline pipeline_;
};

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "../config/obstacle_bbox.json";
    if (argc > 1) {
        config_path = argv[1];
    }

    obstacle_bbox::BboxConfig config;
    if (!loadConfig(config_path, config)) {
        return 1;
    }

    void* dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[obstacle_bbox] Failed to initialize dora context" << std::endl;
        return 1;
    }

    std::cout << "[obstacle_bbox] Ready, node_version=" << kNodeVersion
              << ", schema=" << obstacle_bbox::kObstacleListSchemaVersion
              << ", frame_id=" << config.frame_id << std::endl;

    try {
        ObstacleBboxNode node(dora_context, config);
        node.run();
    } catch (const std::exception& error) {
        std::cerr << "[obstacle_bbox] " << error.what() << std::endl;
        free_dora_context(dora_context);
        return 1;
    }
    free_dora_context(dora_context);
    return 0;
}
