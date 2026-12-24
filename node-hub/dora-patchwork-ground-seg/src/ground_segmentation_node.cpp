// Patchwork++ 地面分割 dora 节点：输入一帧 XYZI 点云，输出地面点与非地面点两路点云，
// 以及一帧地面分割信息 JSON（点数统计 + 时延），供下游聚类/可通行区域与验收节点使用。
//
// 用法：ground_segmentation_node [config.json]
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

#include "ground_segmentation/ground_segmenter.hpp"
#include "ground_segmentation/pointcloud_codec.hpp"

namespace {

constexpr const char *kPointCloudTopic = "pointcloud";
constexpr const char *kGroundTopic = "ground_pointcloud";
constexpr const char *kNonGroundTopic = "nonground_pointcloud";
constexpr const char *kInfoTopic = "ground_segmentation_info";

bool loadConfig(const std::string &path, ground_segmentation::SegmenterConfig &config) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "[ground_segmentation] Cannot open configuration " << path << std::endl;
        return false;
    }

    try {
        nlohmann::json json_config;
        file >> json_config;

        config.frame_id = json_config.value("frame_id", config.frame_id);
        config.verbose = json_config.value("verbose", config.verbose);
        config.sensor_height = json_config.value("sensor_height", config.sensor_height);
        config.num_iter = json_config.value("num_iter", config.num_iter);
        config.num_lpr = json_config.value("num_lpr", config.num_lpr);
        config.num_min_pts = json_config.value("num_min_pts", config.num_min_pts);
        config.th_seeds = json_config.value("th_seeds", config.th_seeds);
        config.th_dist = json_config.value("th_dist", config.th_dist);
        config.th_seeds_v = json_config.value("th_seeds_v", config.th_seeds_v);
        config.th_dist_v = json_config.value("th_dist_v", config.th_dist_v);
        config.uprightness_thr = json_config.value("uprightness_thr", config.uprightness_thr);
        config.adaptive_seed_selection_margin =
            json_config.value("adaptive_seed_selection_margin",
                              config.adaptive_seed_selection_margin);
        config.RNR_ver_angle_thr =
            json_config.value("RNR_ver_angle_thr", config.RNR_ver_angle_thr);
        config.RNR_intensity_thr =
            json_config.value("RNR_intensity_thr", config.RNR_intensity_thr);
        config.enable_RNR = json_config.value("enable_RNR", config.enable_RNR);
        config.enable_RVPF = json_config.value("enable_RVPF", config.enable_RVPF);
        config.enable_TGR = json_config.value("enable_TGR", config.enable_TGR);
    } catch (const std::exception &error) {
        std::cerr << "[ground_segmentation] Invalid configuration: " << error.what() << std::endl;
        return false;
    }

    if (config.sensor_height <= 0.0 || config.num_iter <= 0 || config.num_lpr <= 0 ||
        config.num_min_pts <= 0 || config.th_dist <= 0.0) {
        std::cerr << "[ground_segmentation] Config requires positive sensor_height/th_dist and "
                     "positive num_iter/num_lpr/num_min_pts"
                  << std::endl;
        return false;
    }
    return true;
}

class GroundSegmentationNode {
public:
    GroundSegmentationNode(void *dora_context, const ground_segmentation::SegmenterConfig &config)
        : dora_context_(dora_context), segmenter_(config), config_(config) {}

    void run() {
        while (true) {
            void *event = dora_next_event(dora_context_);
            if (event == nullptr) {
                std::cerr << "[ground_segmentation] Unexpected end of dora events" << std::endl;
                break;
            }

            const DoraEventType event_type = read_dora_event_type(event);
            if (event_type == DoraEventType_Input) {
                char *id = nullptr;
                std::size_t id_len = 0;
                char *data = nullptr;
                std::size_t data_len = 0;
                read_dora_input_id(event, &id, &id_len);
                read_dora_input_data(event, &data, &data_len);
                const std::string topic(id, id_len);
                if (topic == kPointCloudTopic) {
                    handlePointCloud(data, data_len);
                }
            } else if (event_type == DoraEventType_Stop) {
                std::cout << "[ground_segmentation] Received stop event" << std::endl;
                free_dora_event(event);
                break;
            }
            free_dora_event(event);
        }
    }

private:
    void handlePointCloud(const char *data, std::size_t data_len) {
        const auto processing_begin = std::chrono::steady_clock::now();

        ground_segmentation::PointCloudFrame frame;
        frame.header.frame_id = config_.frame_id;
        if (!ground_segmentation::decodeXyzi(data, data_len, frame)) {
            std::cerr << "[ground_segmentation] Invalid point cloud frame" << std::endl;
            return;
        }

        const ground_segmentation::SegmentationResult result = segmenter_.process(frame);
        const ground_segmentation::CloudHeader header{config_.frame_id, frame.header.timestamp};

        const ground_segmentation::PointCloudFrame ground_frame{header, result.ground};
        const ground_segmentation::PointCloudFrame nonground_frame{header, result.nonground};
        const std::vector<char> ground_data = ground_segmentation::encodeXyzi(ground_frame);
        const std::vector<char> nonground_data = ground_segmentation::encodeXyzi(nonground_frame);
        const double processing_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - processing_begin)
                                         .count();

        if (dora_send_output(dora_context_, kGroundTopic, std::strlen(kGroundTopic),
                             ground_data.data(), ground_data.size()) != 0) {
            std::cerr << "[ground_segmentation] Failed to publish " << kGroundTopic << std::endl;
        }
        if (dora_send_output(dora_context_, kNonGroundTopic, std::strlen(kNonGroundTopic),
                             nonground_data.data(), nonground_data.size()) != 0) {
            std::cerr << "[ground_segmentation] Failed to publish " << kNonGroundTopic
                      << std::endl;
        }

        // 信息 JSON：点数统计 + 本帧时延，验收节点据此核对划分完整性与处理时延。
        nlohmann::json info;
        info["version"] = ground_segmentation::kSegmentationInfoSchemaVersion;
        info["header"] = {{"frame_id", config_.frame_id}, {"timestamp", frame.header.timestamp}};
        info["counts"] = {{"input", frame.points.size()},
                          {"ground", result.ground.size()},
                          {"nonground", result.nonground.size()}};
        info["latency_ms"] = {{"segment", result.segment_ms}, {"processing", processing_ms}};
        const std::string info_text = info.dump();
        if (dora_send_output(dora_context_, kInfoTopic, std::strlen(kInfoTopic), info_text.data(),
                             info_text.size()) != 0) {
            std::cerr << "[ground_segmentation] Failed to publish " << kInfoTopic << std::endl;
        }

        std::cout << "[ground_segmentation] timestamp=" << frame.header.timestamp
                  << " input_points=" << frame.points.size()
                  << " ground=" << result.ground.size()
                  << " nonground=" << result.nonground.size()
                  << " segment_ms=" << result.segment_ms
                  << " processing_ms=" << processing_ms << std::endl;
    }

    void *dora_context_;
    ground_segmentation::GroundSegmenter segmenter_;
    ground_segmentation::SegmenterConfig config_;
};

}  // namespace

int main(int argc, char **argv) {
    std::string config_path = "../config/ground_segmentation.json";
    if (argc > 1) {
        config_path = argv[1];
    }

    ground_segmentation::SegmenterConfig config;
    if (!loadConfig(config_path, config)) {
        return 1;
    }

    void *dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[ground_segmentation] Failed to initialize dora context" << std::endl;
        return 1;
    }

    std::cout << "[ground_segmentation] Ready, node_version="
              << ground_segmentation::kNodeVersion
              << ", info_schema=" << ground_segmentation::kSegmentationInfoSchemaVersion
              << ", frame_id=" << config.frame_id << std::endl;

    GroundSegmentationNode node(dora_context, config);
    node.run();
    free_dora_context(dora_context);
    return 0;
}
