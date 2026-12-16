#include <cstddef>
#include <cstdint>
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

#include "euclidean_cluster/objects_json.hpp"
#include "euclidean_cluster/pipeline.hpp"
#include "euclidean_cluster/pointcloud_codec.hpp"

namespace {

constexpr const char* kPointCloudTopic = "pointcloud";
constexpr const char* kObjectTopic = "LidarRawObject";
constexpr const char* kClusterTopic = "clustered_pointcloud";

/// 节点配置。算法参数与原始 PolarGridBase 构造函数参数一一对应，
/// 其余阈值固定在 pipeline 中（与原始 main.cpp 一致）。
struct NodeConfig {
    euclidean_cluster::PolarGridConfig cluster;
    std::string frame_id{"lidar"};
};

bool loadConfig(const std::string& path, NodeConfig& config) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "[euclidean_cluster] Cannot open configuration " << path << std::endl;
        return false;
    }

    try {
        nlohmann::json json_config;
        file >> json_config;

        config.frame_id = json_config.value("frame_id", config.frame_id);
        config.cluster.polar_angle_deg =
            json_config.value("polar_angle_deg", config.cluster.polar_angle_deg);
        config.cluster.polar_range_size =
            json_config.value("polar_range_size", config.cluster.polar_range_size);
        config.cluster.max_range = json_config.value("max_range", config.cluster.max_range);
        config.cluster.max_z_height =
            json_config.value("max_z_height", config.cluster.max_z_height);
        config.cluster.min_cluster_points =
            json_config.value("min_cluster_points", config.cluster.min_cluster_points);
        config.cluster.max_cluster_points =
            json_config.value("max_cluster_points", config.cluster.max_cluster_points);
    } catch (const std::exception& error) {
        std::cerr << "[euclidean_cluster] Invalid configuration: " << error.what() << std::endl;
        return false;
    }

    if (config.cluster.polar_angle_deg <= 0.0F || config.cluster.polar_range_size <= 0.0F ||
        config.cluster.max_range <= 0.0F || config.cluster.min_cluster_points == 0) {
        std::cerr << "[euclidean_cluster] Config requires positive angle/range and at least "
                     "one point per cluster"
                  << std::endl;
        return false;
    }
    return true;
}

class EuclideanClusterNode {
public:
    EuclideanClusterNode(void* dora_context, const NodeConfig& config)
        : dora_context_(dora_context), pipeline_(config.cluster), frame_id_(config.frame_id) {}

    void run() {
        while (true) {
            void* event = dora_next_event(dora_context_);
            if (event == nullptr) {
                std::cerr << "[euclidean_cluster] Unexpected end of dora events" << std::endl;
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
                std::cout << "[euclidean_cluster] Received stop event" << std::endl;
                free_dora_event(event);
                break;
            }
            free_dora_event(event);
        }
    }

private:
    void handlePointCloud(const char* data, std::size_t data_len) {
        euclidean_cluster::PointCloudFrame frame;
        frame.header.frame_id = frame_id_;
        if (!euclidean_cluster::decodeXyzi(data, data_len, frame)) {
            std::cerr << "[euclidean_cluster] Invalid point cloud frame" << std::endl;
            return;
        }

        const euclidean_cluster::ClusterResult result = pipeline_.process(frame.points);
        const euclidean_cluster::CloudHeader header{frame_id_, frame.header.timestamp};

        // 与原始实现一致：只有检测到簇时才发布目标 JSON。
        if (result.cluster_count != 0) {
            const std::string objects_json =
                euclidean_cluster::objectsToJson(header, result.objects);
            if (dora_send_output(dora_context_, kObjectTopic, std::strlen(kObjectTopic),
                                 objects_json.data(), objects_json.size()) != 0) {
                std::cerr << "[euclidean_cluster] Failed to publish " << kObjectTopic
                          << std::endl;
            }
        } else {
            std::cout << "[euclidean_cluster] No clusters, skip " << kObjectTopic << std::endl;
        }

        // 与原始实现一致：点云输出每帧都发布（可能为空）。
        const euclidean_cluster::PointCloudFrame cluster_frame{header, result.clustered_points};
        const std::vector<char> cluster_data = euclidean_cluster::encodeXyzi(cluster_frame);
        if (dora_send_output(dora_context_, kClusterTopic, std::strlen(kClusterTopic),
                             cluster_data.data(), cluster_data.size()) != 0) {
            std::cerr << "[euclidean_cluster] Failed to publish " << kClusterTopic << std::endl;
        }

        std::cout << "[euclidean_cluster] timestamp=" << frame.header.timestamp
                  << " input_points=" << frame.points.size()
                  << " clusters=" << result.cluster_count
                  << " objects=" << result.objects.size() << std::endl;
    }

    void* dora_context_;
    euclidean_cluster::EuclideanClusterPipeline pipeline_;
    std::string frame_id_;
};

}  // namespace

int main(int argc, char** argv) {
    std::string config_path =
        "../modules/perception/euclidean_cluster/config/euclidean_cluster.json";
    if (argc > 1) {
        config_path = argv[1];
    }

    NodeConfig config;
    if (!loadConfig(config_path, config)) {
        return 1;
    }

    void* dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[euclidean_cluster] Failed to initialize dora context" << std::endl;
        return 1;
    }

    std::cout << "[euclidean_cluster] Ready, schema="
              << euclidean_cluster::kObjectsSchemaVersion << ", frame_id=" << config.frame_id
              << std::endl;
    // 栅格维度在构造时校验，非法配置在这里以可读错误退出而不是 terminate。
    try {
        EuclideanClusterNode node(dora_context, config);
        node.run();
    } catch (const std::exception& error) {
        std::cerr << "[euclidean_cluster] " << error.what() << std::endl;
        free_dora_context(dora_context);
        return 1;
    }
    free_dora_context(dora_context);
    return 0;
}
