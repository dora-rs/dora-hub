// 输出汇与 dora 内验收节点：接收回放点云、地面点、非地面点与信息 JSON，
// 在数据流内部完成划分完整性、地面几何、抽查点判定与时延的断言，
// 逐帧写 frames.jsonl，最后打印 RESULT: PASS|FAIL。
//
// 用法：ground_sink <out_dir> [--expect-frames N] [--expect-input-points N]
//                   [--plane a,b,c] [--ground-tol T] [--min-ground-ratio R]
//                   [--probe x,y,z,ground|nonground]... [--max-avg-ms MS]
//
// --plane a,b,c  ：场景地面方程 z = a*x + b*y + c（m），用于地面点几何抽查
// --ground-tol T ：地面点到该平面的允许偏差（m），默认 0.20
// --ground-inlier-min R：每帧落在平面 ±T 内的地面点比例下限（默认检查 0.995）
// --min-ground-ratio R：每帧地面点占输入点比例的下限
// --probe        ：可重复；对指定坐标找到最近的输入点，核对它被划到地面还是非地面
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

extern "C" {
#include "node_api.h"
}

#include "ground_segmentation/pointcloud_codec.hpp"

namespace {

constexpr const char *kPointCloudTopic = "pointcloud";
constexpr const char *kGroundTopic = "ground_pointcloud";
constexpr const char *kNonGroundTopic = "nonground_pointcloud";
constexpr const char *kInfoTopic = "ground_segmentation_info";

using PointKey = std::array<std::uint32_t, 3>;

PointKey keyOf(const ground_segmentation::PointXYZI &point) {
    PointKey key{};
    std::memcpy(&key[0], &point.x, sizeof(float));
    std::memcpy(&key[1], &point.y, sizeof(float));
    std::memcpy(&key[2], &point.z, sizeof(float));
    return key;
}

struct Probe {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    bool expected_ground = true;
};

struct FrameRecord {
    bool has_input = false;
    bool has_ground = false;
    bool has_nonground = false;
    bool has_info = false;
    std::size_t input_points = 0;
    std::size_t ground_points = 0;
    std::size_t nonground_points = 0;
    double segment_ms = 0.0;
    double processing_ms = 0.0;
    ground_segmentation::PointCloud input;
    std::set<PointKey> ground_keys;
    std::set<PointKey> nonground_keys;
};

struct Expectation {
    long frames{-1};
    long input_points{-1};
    bool has_plane{false};
    double plane_a{0.0};
    double plane_b{0.0};
    double plane_c{0.0};
    double ground_tol{0.20};
    double ground_inlier_min{0.995};
    double min_ground_ratio{-1.0};
    double max_avg_ms{-1.0};
    std::vector<Probe> probes;
};

bool parseProbe(const std::string &text, Probe &probe) {
    // 形如 "8.0,3.0,0.0,ground"
    std::vector<std::string> parts;
    std::string current;
    for (const char character : text) {
        if (character == ',') {
            parts.push_back(current);
            current.clear();
        } else {
            current.push_back(character);
        }
    }
    parts.push_back(current);
    if (parts.size() != 4) {
        return false;
    }
    probe.x = std::atof(parts[0].c_str());
    probe.y = std::atof(parts[1].c_str());
    probe.z = std::atof(parts[2].c_str());
    probe.expected_ground = parts[3] == "ground";
    return parts[3] == "ground" || parts[3] == "nonground";
}

bool parsePlane(const std::string &text, Expectation &expectation) {
    // 形如 "0.1405,0,0"（a,b,c）
    std::vector<std::string> parts;
    std::string current;
    for (const char character : text) {
        if (character == ',') {
            parts.push_back(current);
            current.clear();
        } else {
            current.push_back(character);
        }
    }
    parts.push_back(current);
    if (parts.size() != 3) {
        return false;
    }
    expectation.plane_a = std::atof(parts[0].c_str());
    expectation.plane_b = std::atof(parts[1].c_str());
    expectation.plane_c = std::atof(parts[2].c_str());
    expectation.has_plane = true;
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    const std::string output_dir = argc > 1 ? argv[1] : "sink_output";
    Expectation expectation;
    for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--probe") {
            if (i + 1 >= argc) {
                std::cerr << "[ground_sink] --probe requires a value" << std::endl;
                return 1;
            }
            Probe probe;
            if (!parseProbe(argv[++i], probe)) {
                std::cerr << "[ground_sink] Invalid --probe value: " << argv[i] << std::endl;
                return 1;
            }
            expectation.probes.push_back(probe);
            continue;
        }
        if (i + 1 >= argc) {
            std::cerr << "[ground_sink] " << option << " requires a value" << std::endl;
            return 1;
        }
        const std::string value = argv[++i];
        if (option == "--expect-frames") {
            expectation.frames = std::atol(value.c_str());
        } else if (option == "--expect-input-points") {
            expectation.input_points = std::atol(value.c_str());
        } else if (option == "--plane") {
            if (!parsePlane(value, expectation)) {
                std::cerr << "[ground_sink] Invalid --plane value: " << value << std::endl;
                return 1;
            }
        } else if (option == "--ground-tol") {
            expectation.ground_tol = std::atof(value.c_str());
        } else if (option == "--ground-inlier-min") {
            expectation.ground_inlier_min = std::atof(value.c_str());
        } else if (option == "--min-ground-ratio") {
            expectation.min_ground_ratio = std::atof(value.c_str());
        } else if (option == "--max-avg-ms") {
            expectation.max_avg_ms = std::atof(value.c_str());
        } else {
            std::cerr << "[ground_sink] Unknown option: " << option << std::endl;
            return 1;
        }
    }

    std::error_code create_error;
    std::filesystem::create_directories(output_dir, create_error);
    std::ofstream frames_file(std::filesystem::path(output_dir) / "frames.jsonl",
                              std::ios::binary);
    if (!frames_file) {
        std::cerr << "[ground_sink] Cannot write to " << output_dir << std::endl;
        return 1;
    }

    void *dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[ground_sink] Failed to initialize dora context" << std::endl;
        return 1;
    }

    std::map<double, FrameRecord> frames;  // 以时间戳对齐四路输入
    std::vector<double> segment_latencies;
    std::vector<double> processing_latencies;

    while (true) {
        void *event = dora_next_event(dora_context);
        if (event == nullptr) {
            std::cerr << "[ground_sink] Unexpected end of dora events" << std::endl;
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

            if (topic == kPointCloudTopic || topic == kGroundTopic ||
                topic == kNonGroundTopic) {
                ground_segmentation::PointCloudFrame frame;
                if (!ground_segmentation::decodeXyzi(data, data_len, frame)) {
                    std::cerr << "[ground_sink] Invalid point cloud on " << topic << std::endl;
                    free_dora_event(event);
                    free_dora_context(dora_context);
                    return 1;
                }
                FrameRecord &record = frames[frame.header.timestamp];
                if (topic == kPointCloudTopic) {
                    record.has_input = true;
                    record.input_points = frame.points.size();
                    record.input = frame.points;
                } else if (topic == kGroundTopic) {
                    record.has_ground = true;
                    record.ground_points = frame.points.size();
                    for (const auto &point : frame.points) {
                        record.ground_keys.insert(keyOf(point));
                    }
                } else {
                    record.has_nonground = true;
                    record.nonground_points = frame.points.size();
                    for (const auto &point : frame.points) {
                        record.nonground_keys.insert(keyOf(point));
                    }
                }
            } else if (topic == kInfoTopic) {
                try {
                    const nlohmann::json info = nlohmann::json::parse(data, data + data_len);
                    const double timestamp = info.at("header").at("timestamp").get<double>();
                    FrameRecord &record = frames[timestamp];
                    record.has_info = true;
                    record.segment_ms = info.at("latency_ms").at("segment").get<double>();
                    record.processing_ms =
                        info.at("latency_ms").at("processing").get<double>();
                    segment_latencies.push_back(record.segment_ms);
                    processing_latencies.push_back(record.processing_ms);
                } catch (const std::exception &error) {
                    std::cerr << "[ground_sink] Invalid info JSON: " << error.what() << std::endl;
                    free_dora_event(event);
                    free_dora_context(dora_context);
                    return 1;
                }
            }
        } else if (event_type == DoraEventType_Stop) {
            std::cout << "[ground_sink] Received stop event" << std::endl;
            free_dora_event(event);
            break;
        }
        free_dora_event(event);
    }

    free_dora_context(dora_context);

    bool passed = true;
    auto check = [&passed](bool condition, const std::string &description) {
        std::cout << "[ground_sink] " << (condition ? "PASS " : "FAIL ") << description
                  << std::endl;
        if (!condition) {
            passed = false;
        }
    };

    std::size_t frame_index = 0;
    bool all_inputs_present = true;
    bool all_partitions_complete = true;
    bool all_input_counts_match = true;
    bool all_ground_inliers_ok = true;
    bool all_ground_ratios_ok = true;
    bool all_probes_match = true;
    double lowest_ground_ratio = 1.0;
    double lowest_inlier_ratio = 1.0;
    std::size_t ground_outliers_total = 0;
    double worst_deviation = 0.0;
    double deviation_sum = 0.0;
    std::size_t deviation_count = 0;

    for (const auto &entry : frames) {
        ++frame_index;
        const double timestamp = entry.first;
        const FrameRecord &record = entry.second;

        all_inputs_present = all_inputs_present && record.has_input && record.has_ground &&
                             record.has_nonground && record.has_info;
        all_partitions_complete =
            all_partitions_complete &&
            (record.ground_points + record.nonground_points == record.input_points);
        if (expectation.input_points >= 0) {
            all_input_counts_match =
                all_input_counts_match &&
                record.input_points == static_cast<std::size_t>(expectation.input_points);
        }

        double frame_max_deviation = 0.0;
        double frame_mean_deviation = 0.0;
        std::size_t frame_outliers = 0;
        double frame_inlier_ratio = 1.0;
        if (expectation.has_plane && !record.ground_keys.empty()) {
            for (const PointKey &key : record.ground_keys) {
                float x = 0.0F;
                float y = 0.0F;
                float z = 0.0F;
                std::memcpy(&x, &key[0], sizeof(float));
                std::memcpy(&y, &key[1], sizeof(float));
                std::memcpy(&z, &key[2], sizeof(float));
                const double predicted = expectation.plane_a * x + expectation.plane_b * y +
                                         expectation.plane_c;
                const double deviation = std::fabs(static_cast<double>(z) - predicted);
                frame_max_deviation = std::max(frame_max_deviation, deviation);
                frame_mean_deviation += deviation;
                ++deviation_count;
                deviation_sum += deviation;
                if (deviation > expectation.ground_tol) {
                    ++frame_outliers;
                }
            }
            frame_mean_deviation /= static_cast<double>(record.ground_keys.size());
            frame_inlier_ratio =
                1.0 - static_cast<double>(frame_outliers) /
                          static_cast<double>(record.ground_keys.size());
            worst_deviation = std::max(worst_deviation, frame_max_deviation);
            ground_outliers_total += frame_outliers;
            lowest_inlier_ratio = std::min(lowest_inlier_ratio, frame_inlier_ratio);
            if (expectation.ground_inlier_min >= 0.0) {
                all_ground_inliers_ok =
                    all_ground_inliers_ok && frame_inlier_ratio >= expectation.ground_inlier_min;
            }
        }

        nlohmann::json probes_json = nlohmann::json::array();
        for (const Probe &probe : expectation.probes) {
            // 找最近的输入点，再按坐标精确匹配它被划到哪一路输出。
            std::size_t nearest_index = 0;
            double nearest_distance = std::numeric_limits<double>::max();
            for (std::size_t i = 0; i < record.input.size(); ++i) {
                const double dx = record.input[i].x - probe.x;
                const double dy = record.input[i].y - probe.y;
                const double dz = record.input[i].z - probe.z;
                const double distance = dx * dx + dy * dy + dz * dz;
                if (distance < nearest_distance) {
                    nearest_distance = distance;
                    nearest_index = i;
                }
            }
            bool found = !record.input.empty();
            bool is_ground = false;
            bool classified = false;
            ground_segmentation::PointXYZI nearest;
            if (found) {
                nearest = record.input[nearest_index];
                const PointKey key = keyOf(nearest);
                is_ground = record.ground_keys.count(key) != 0;
                const bool is_nonground = record.nonground_keys.count(key) != 0;
                classified = is_ground != is_nonground;
            }
            const bool match = found && classified && is_ground == probe.expected_ground;
            all_probes_match = all_probes_match && match;

            probes_json.push_back(
                {{"probe", {probe.x, probe.y, probe.z}},
                 {"nearest_input", {nearest.x, nearest.y, nearest.z}},
                 {"distance_m", found ? std::sqrt(nearest_distance) : -1.0},
                 {"label", is_ground ? "ground" : (classified ? "nonground" : "unclassified")},
                 {"expected", probe.expected_ground ? "ground" : "nonground"},
                 {"match", match}});

            std::cout << "[ground_sink] probe (" << probe.x << ", " << probe.y << ", "
                      << probe.z << ") -> nearest (" << nearest.x << ", " << nearest.y << ", "
                      << nearest.z << ") label=" << (is_ground ? "ground" : "nonground")
                      << " expected=" << (probe.expected_ground ? "ground" : "nonground")
                      << (match ? " MATCH" : " MISMATCH") << std::endl;
        }

        const double ground_ratio = record.input_points == 0
                                        ? 0.0
                                        : static_cast<double>(record.ground_points) /
                                              static_cast<double>(record.input_points);
        if (expectation.min_ground_ratio >= 0.0) {
            lowest_ground_ratio = std::min(lowest_ground_ratio, ground_ratio);
            all_ground_ratios_ok =
                all_ground_ratios_ok && ground_ratio >= expectation.min_ground_ratio;
        }
        nlohmann::json line;
        line["frame"] = frame_index;
        line["timestamp"] = timestamp;
        line["input_points"] = record.input_points;
        line["ground_points"] = record.ground_points;
        line["nonground_points"] = record.nonground_points;
        line["ground_ratio"] = ground_ratio;
        line["ground_max_deviation_m"] = frame_max_deviation;
        line["ground_mean_deviation_m"] = frame_mean_deviation;
        line["ground_plane_outliers"] = frame_outliers;
        line["ground_plane_inlier_ratio"] = frame_inlier_ratio;
        line["segment_ms"] = record.segment_ms;
        line["processing_ms"] = record.processing_ms;
        line["probes"] = probes_json;
        frames_file << line.dump() << '\n';

        std::cout << "[ground_sink] frame " << frame_index << " timestamp=" << timestamp
                  << " input=" << record.input_points << " ground=" << record.ground_points
                  << " nonground=" << record.nonground_points
                  << " ground_ratio=" << ground_ratio
                  << " segment_ms=" << record.segment_ms
                  << " processing_ms=" << record.processing_ms << std::endl;
    }
    frames_file.flush();

    double segment_avg = 0.0;
    double segment_max = 0.0;
    double processing_avg = 0.0;
    double processing_max = 0.0;
    for (const double value : segment_latencies) {
        segment_avg += value;
        segment_max = std::max(segment_max, value);
    }
    for (const double value : processing_latencies) {
        processing_avg += value;
        processing_max = std::max(processing_max, value);
    }
    if (!segment_latencies.empty()) {
        segment_avg /= static_cast<double>(segment_latencies.size());
    }
    if (!processing_latencies.empty()) {
        processing_avg /= static_cast<double>(processing_latencies.size());
    }

    std::cout << "[ground_sink] frames=" << frames.size() << " segment_ms avg=" << segment_avg
              << " max=" << segment_max << " processing_ms avg=" << processing_avg
              << " max=" << processing_max << std::endl;
    if (expectation.has_plane && deviation_count != 0) {
        std::cout << "[ground_sink] ground deviation vs plane z=" << expectation.plane_a
                  << "*x+" << expectation.plane_b << "*y+" << expectation.plane_c
                  << " : max=" << worst_deviation
                  << " mean=" << (deviation_sum / static_cast<double>(deviation_count))
                  << " tol=" << expectation.ground_tol
                  << " outliers=" << ground_outliers_total
                  << " lowest_inlier_ratio=" << lowest_inlier_ratio << std::endl;
    }

    check(!frames.empty(), "received at least one frame");
    if (expectation.frames >= 0) {
        check(frames.size() == static_cast<std::size_t>(expectation.frames),
              "frames == " + std::to_string(expectation.frames));
    }
    check(all_inputs_present, "every frame has pointcloud/ground/nonground/info");
    check(all_partitions_complete, "ground + nonground == input points on every frame");
    if (expectation.input_points >= 0) {
        check(all_input_counts_match,
              "input points per frame == " + std::to_string(expectation.input_points));
    }
    if (expectation.has_plane) {
        check(all_ground_inliers_ok,
              "ground plane inlier ratio >= " + std::to_string(expectation.ground_inlier_min) +
                  " within " + std::to_string(expectation.ground_tol) + " m");
    }
    if (!expectation.probes.empty()) {
        check(all_probes_match, "probe points classified as expected");
    }
    if (expectation.min_ground_ratio >= 0.0) {
        check(all_ground_ratios_ok,
              "lowest ground ratio " + std::to_string(lowest_ground_ratio) + " >= " +
                  std::to_string(expectation.min_ground_ratio));
    }
    if (expectation.max_avg_ms >= 0.0) {
        check(segment_avg <= expectation.max_avg_ms,
              "segment_ms average <= " + std::to_string(expectation.max_avg_ms));
    }

    std::cout << "[ground_sink] RESULT: " << (passed ? "PASS" : "FAIL") << std::endl;
    return passed ? 0 : 1;
}
