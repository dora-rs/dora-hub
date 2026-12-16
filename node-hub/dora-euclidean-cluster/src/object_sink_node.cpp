#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

extern "C" {
#include "node_api.h"
}

#include "euclidean_cluster/pointcloud_codec.hpp"

// 输出汇与 dora 内验收节点：把 LidarRawObject 逐帧写入 objects.jsonl，
// 并按命令行期望值检查帧数/每帧目标数/簇点云帧数与每帧点数，最后打印 RESULT: PASS|FAIL。
//
// 用法：object_sink <out_dir> [--expect-frames N] [--expect-objects-per-frame N]
//                       [--expect-cloud-frames N] [--expect-points N]
namespace {

constexpr const char* kObjectTopic = "LidarRawObject";
constexpr const char* kClusterTopic = "clustered_pointcloud";

struct Expectation {
    long expect_frames{-1};
    long expect_objects_per_frame{-1};
    long expect_cloud_frames{-1};
    long expect_points{-1};
};

}  // namespace

int main(int argc, char** argv) {
    const std::string output_dir = argc > 1 ? argv[1] : "sink_output";
    Expectation expectation;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string option = argv[i];
        const long value = std::atol(argv[i + 1]);
        if (option == "--expect-frames") {
            expectation.expect_frames = value;
        } else if (option == "--expect-objects-per-frame") {
            expectation.expect_objects_per_frame = value;
        } else if (option == "--expect-cloud-frames") {
            expectation.expect_cloud_frames = value;
        } else if (option == "--expect-points") {
            expectation.expect_points = value;
        } else {
            std::cerr << "[object_sink] Unknown option: " << option << std::endl;
            return 1;
        }
    }

    std::error_code create_error;
    std::filesystem::create_directories(output_dir, create_error);
    std::ofstream objects_file(std::filesystem::path(output_dir) / "objects.jsonl",
                               std::ios::binary);
    if (!objects_file) {
        std::cerr << "[object_sink] Cannot write to " << output_dir << std::endl;
        return 1;
    }

    void* dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[object_sink] Failed to initialize dora context" << std::endl;
        return 1;
    }

    std::size_t object_frames = 0;
    std::size_t cloud_frames = 0;
    std::size_t cloud_decode_errors = 0;
    std::size_t object_count_total = 0;
    std::vector<std::size_t> objects_per_frame;
    std::vector<std::size_t> points_per_frame;

    while (true) {
        void* event = dora_next_event(dora_context);
        if (event == nullptr) {
            std::cerr << "[object_sink] Unexpected end of dora events" << std::endl;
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

            if (topic == kObjectTopic) {
                ++object_frames;
                std::size_t frame_objects = 0;
                try {
                    const nlohmann::json message = nlohmann::json::parse(data, data + data_len);
                    frame_objects = message.at("objs").size();
                    // 每帧压成一行写盘，objects.jsonl 的行数即帧数。
                    objects_file << message.dump() << '\n';
                    objects_file.flush();
                } catch (const std::exception& error) {
                    std::cerr << "[object_sink] Invalid LidarRawObject JSON: " << error.what()
                              << std::endl;
                    free_dora_event(event);
                    free_dora_context(dora_context);
                    return 1;
                }
                object_count_total += frame_objects;
                objects_per_frame.push_back(frame_objects);
                std::cout << "[object_sink] objects frame " << object_frames
                          << " objects=" << frame_objects << " bytes=" << data_len
                          << std::endl;
            } else if (topic == kClusterTopic) {
                euclidean_cluster::PointCloudFrame frame;
                frame.header.frame_id = "lidar";
                if (!euclidean_cluster::decodeXyzi(data, data_len, frame)) {
                    // 解码失败不能只记日志：否则「丢一帧云」会被静默放过。
                    ++cloud_decode_errors;
                    std::cerr << "[object_sink] Invalid clustered point cloud" << std::endl;
                } else {
                    ++cloud_frames;
                    points_per_frame.push_back(frame.points.size());
                    std::cout << "[object_sink] cloud frame " << cloud_frames
                              << " points=" << frame.points.size()
                              << " timestamp=" << frame.header.timestamp << std::endl;
                }
            }
        } else if (event_type == DoraEventType_Stop) {
            std::cout << "[object_sink] Received stop event" << std::endl;
            free_dora_event(event);
            break;
        }
        free_dora_event(event);
    }

    free_dora_context(dora_context);

    bool passed = true;
    auto check = [&passed](bool condition, const std::string& description) {
        std::cout << "[object_sink] " << (condition ? "PASS " : "FAIL ") << description
                  << std::endl;
        if (!condition) {
            passed = false;
        }
    };

    std::cout << "[object_sink] object_frames=" << object_frames
              << " cloud_frames=" << cloud_frames
              << " cloud_decode_errors=" << cloud_decode_errors
              << " objects_total=" << object_count_total << std::endl;

    if (expectation.expect_frames >= 0) {
        check(object_frames == static_cast<std::size_t>(expectation.expect_frames),
              "object frames == " + std::to_string(expectation.expect_frames));
    }
    if (expectation.expect_objects_per_frame >= 0) {
        bool all_match = !objects_per_frame.empty();
        for (const std::size_t count : objects_per_frame) {
            all_match = all_match &&
                        count == static_cast<std::size_t>(expectation.expect_objects_per_frame);
        }
        check(all_match, "objects per frame == " +
                              std::to_string(expectation.expect_objects_per_frame));
    }
    if (expectation.expect_cloud_frames >= 0) {
        check(cloud_frames == static_cast<std::size_t>(expectation.expect_cloud_frames),
              "cloud frames == " + std::to_string(expectation.expect_cloud_frames));
    }
    check(cloud_decode_errors == 0,
          "clustered point cloud frames decoded (" + std::to_string(cloud_decode_errors) +
              " invalid)");
    if (expectation.expect_points >= 0) {
        bool all_match = !points_per_frame.empty();
        for (const std::size_t count : points_per_frame) {
            all_match = all_match && count == static_cast<std::size_t>(expectation.expect_points);
        }
        check(all_match, "cloud points per frame == " +
                              std::to_string(expectation.expect_points));
    }

    std::cout << "[object_sink] RESULT: " << (passed ? "PASS" : "FAIL") << std::endl;
    return passed ? 0 : 1;
}
