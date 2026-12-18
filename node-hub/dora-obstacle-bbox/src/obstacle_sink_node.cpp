#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

extern "C" {
#include "node_api.h"
}

// 输出汇与 dora 内验收节点：把 ObstacleList 逐帧落盘，并在数据流内断言
//   1) 字段完整性（尺寸 / 位姿 / 坐标系 / 质量标识 / 角点几何自洽）
//   2) 每帧障碍物数量与逐目标几何真值（位置、长宽高、yaw、质量状态）
//   3) 过滤计数（min_cluster_points / 尺寸上限）与质量标识（sparse / truncated）
//   4) 处理时延（来自 obstacle_bbox_info）
// 最后打印 RESULT: PASS|FAIL，失败时进程返回 1。
//
// 用法：obstacle_sink <out_dir> [选项...]
//   --expect-frames N              障碍物列表帧数
//   --expect-obstacles N           每帧障碍物数量
//   --expect-obstacle SPEC         逐目标真值，可重复：
//                                  id,x,y,z,l,w,h,yaw_deg,status[,tol_pos,tol_size,tol_yaw_deg]
//   --expect-frame-id NAME         期望的 header.frame_id
//   --expect-filtered-small N      filtered_small_clusters
//   --expect-filtered-size N       filtered_size_clusters
//   --expect-sparse N              sparse 目标数
//   --expect-truncated N           truncated 目标数
//   --max-avg-ms MS                obb_ms 平均值上限
//   --tol-pos M / --tol-size M / --tol-yaw-deg DEG   全局容差
namespace {

constexpr const char* kObstacleTopic = "ObstacleList";
constexpr const char* kInfoTopic = "obstacle_bbox_info";
constexpr const char* kSchemaVersion = "1.0.0";
constexpr double kPi = 3.14159265358979323846;

struct ExpectObstacle {
    int cluster_id{0};
    double x{0.0};
    double y{0.0};
    double z{0.0};
    double length{0.0};
    double width{0.0};
    double height{0.0};
    double yaw_deg{0.0};
    std::string status;
    bool has_status{false};
    double tol_pos{-1.0};
    double tol_size{-1.0};
    double tol_yaw_deg{-1.0};
};

struct Expectation {
    long frames{-1};
    long obstacles_per_frame{-1};
    std::string frame_id;
    long filtered_small{-1};
    long filtered_size{-1};
    long sparse{-1};
    long truncated{-1};
    long thin{-1};
    double max_avg_ms{-1.0};
    double tol_pos{0.25};
    double tol_size{0.30};
    double tol_yaw_deg{8.0};
    std::vector<ExpectObstacle> obstacles;
};

class Checker {
public:
    void require(bool condition, const std::string& what) {
        if (condition) {
            return;
        }
        passed_ = false;
        if (reported_.insert(what).second) {
            std::cout << "[obstacle_sink] FAIL " << what << std::endl;
        }
    }

    void passLine(const std::string& what) {
        std::cout << "[obstacle_sink] PASS " << what << std::endl;
    }

    bool passed() const { return passed_; }

private:
    bool passed_{true};
    std::set<std::string> reported_;
};

std::vector<std::string> splitComma(const std::string& text) {
    std::vector<std::string> fields;
    std::string current;
    for (const char character : text) {
        if (character == ',') {
            fields.push_back(current);
            current.clear();
        } else {
            current.push_back(character);
        }
    }
    fields.push_back(current);
    for (std::string& field : fields) {
        const std::size_t first = field.find_first_not_of(" \t");
        const std::size_t last = field.find_last_not_of(" \t");
        field = first == std::string::npos ? std::string() : field.substr(first, last - first + 1);
    }
    return fields;
}

bool parseExpectObstacle(const std::string& spec, ExpectObstacle& out, std::string& error) {
    const std::vector<std::string> fields = splitComma(spec);
    if (fields.size() < 8) {
        error = "expect-obstacle needs id,x,y,z,l,w,h,yaw_deg[,status]";
        return false;
    }
    try {
        out.cluster_id = std::stoi(fields[0]);
        out.x = std::stod(fields[1]);
        out.y = std::stod(fields[2]);
        out.z = std::stod(fields[3]);
        out.length = std::stod(fields[4]);
        out.width = std::stod(fields[5]);
        out.height = std::stod(fields[6]);
        out.yaw_deg = std::stod(fields[7]);
        if (fields.size() >= 9 && !fields[8].empty()) {
            out.status = fields[8];
            out.has_status = true;
        }
        if (fields.size() >= 10) {
            out.tol_pos = std::stod(fields[9]);
        }
        if (fields.size() >= 11) {
            out.tol_size = std::stod(fields[10]);
        }
        if (fields.size() >= 12) {
            out.tol_yaw_deg = std::stod(fields[11]);
        }
    } catch (const std::exception&) {
        error = "expect-obstacle has a non-numeric field: " + spec;
        return false;
    }
    return true;
}

double yawDifferenceDegrees(double actual_rad, double expected_deg) {
    const double actual_deg = actual_rad * 180.0 / kPi;
    double difference = std::fmod(std::fabs(actual_deg - expected_deg), 180.0);
    if (difference > 90.0) {
        difference = 180.0 - difference;
    }
    return difference;
}

/// 字段完整性 + 几何自洽检查，返回空字符串表示通过。
std::string checkStructure(const nlohmann::json& message, const std::string& expected_frame_id) {
    if (!message.is_object()) {
        return "message is not a JSON object";
    }
    if (message.value("version", std::string()) != kSchemaVersion) {
        return "version != " + std::string(kSchemaVersion);
    }
    if (message.value("schema", std::string()) != "dora_nav.obstacle_list") {
        return "schema != dora_nav.obstacle_list";
    }
    if (!message.contains("units") || !message["units"].is_object()) {
        return "units missing";
    }
    for (const char* unit : {"length", "angle", "time"}) {
        if (!message["units"].contains(unit)) {
            return std::string("units.") + unit + " missing";
        }
    }
    if (!message.contains("header") || !message["header"].is_object()) {
        return "header missing";
    }
    const nlohmann::json& header = message["header"];
    if (!header.contains("frame_id") || !header["frame_id"].is_string()) {
        return "header.frame_id missing";
    }
    if (expected_frame_id.empty() == false &&
        header["frame_id"].get<std::string>() != expected_frame_id) {
        return "header.frame_id != " + expected_frame_id;
    }
    if (!header.contains("timestamp") || !header["timestamp"].is_number() ||
        !std::isfinite(header["timestamp"].get<double>())) {
        return "header.timestamp invalid";
    }
    if (!message.contains("count") || !message["count"].is_number_integer()) {
        return "count missing";
    }
    if (!message.contains("obstacles") || !message["obstacles"].is_array()) {
        return "obstacles missing";
    }
    const nlohmann::json& obstacles = message["obstacles"];
    if (message["count"].get<long long>() != static_cast<long long>(obstacles.size())) {
        return "count != obstacles.size()";
    }

    for (const nlohmann::json& obstacle : obstacles) {
        if (!obstacle.is_object()) {
            return "obstacle is not an object";
        }
        for (const char* key : {"id", "cluster_id", "shape", "dimensions", "pose", "footprint",
                                "bbox_corners", "centroid", "radius", "quality"}) {
            if (!obstacle.contains(key)) {
                return std::string("obstacle.") + key + " missing";
            }
        }
        if (!obstacle["cluster_id"].is_number_integer()) {
            return "obstacle.cluster_id not an integer";
        }
        const std::string expected_id =
            "obstacle_" + std::to_string(obstacle["cluster_id"].get<long long>());
        if (!obstacle["id"].is_string() || obstacle["id"].get<std::string>() != expected_id) {
            return "obstacle.id != " + expected_id;
        }
        if (obstacle["shape"].get<std::string>() != "box") {
            return "obstacle.shape != box";
        }

        const nlohmann::json& dimensions = obstacle["dimensions"];
        for (const char* key : {"x", "y", "z"}) {
            if (!dimensions.contains(key) || !dimensions[key].is_number() ||
                dimensions[key].get<double>() <= 0.0) {
                return std::string("obstacle.dimensions.") + key + " invalid";
            }
        }
        const double length = dimensions["x"].get<double>();
        const double width = dimensions["y"].get<double>();
        const double height = dimensions["z"].get<double>();

        const nlohmann::json& pose = obstacle["pose"];
        if (!pose.contains("frame_id") || !pose["frame_id"].is_string()) {
            return "obstacle.pose.frame_id missing";
        }
        const nlohmann::json& position = pose.at("position");
        for (const char* key : {"x", "y", "z"}) {
            if (!position.contains(key) || !position[key].is_number() ||
                !std::isfinite(position[key].get<double>())) {
                return std::string("obstacle.pose.position.") + key + " invalid";
            }
        }
        const double center_x = position["x"].get<double>();
        const double center_y = position["y"].get<double>();
        const double center_z = position["z"].get<double>();

        const nlohmann::json& orientation = pose.at("orientation");
        for (const char* key : {"x", "y", "z", "w"}) {
            if (!orientation.contains(key) || !orientation[key].is_number()) {
                return std::string("obstacle.pose.orientation.") + key + " missing";
            }
        }
        const double qx = orientation["x"].get<double>();
        const double qy = orientation["y"].get<double>();
        const double qz = orientation["z"].get<double>();
        const double qw = orientation["w"].get<double>();
        const double norm = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (std::fabs(norm - 1.0) > 1e-6 || std::fabs(qx) > 1e-9 || std::fabs(qy) > 1e-9) {
            return "obstacle.pose.orientation is not a yaw-only unit quaternion";
        }
        if (!pose.contains("yaw") || !pose["yaw"].is_number()) {
            return "obstacle.pose.yaw missing";
        }
        const double yaw = pose["yaw"].get<double>();
        if (std::fabs(yaw) > 0.5 * kPi + 1e-3) {
            return "obstacle.pose.yaw outside [-pi/2, pi/2]";
        }
        if (std::fabs(qz - std::sin(0.5 * yaw)) > 1e-6 ||
            std::fabs(qw - std::cos(0.5 * yaw)) > 1e-6) {
            return "obstacle.pose.orientation inconsistent with yaw";
        }

        const double cos_yaw = std::cos(yaw);
        const double sin_yaw = std::sin(yaw);
        const nlohmann::json& footprint = obstacle["footprint"];
        if (!footprint.is_array() || footprint.size() != 4) {
            return "obstacle.footprint must have 4 points";
        }
        for (const nlohmann::json& point : footprint) {
            if (!point.is_object() || !point.contains("x") || !point.contains("y")) {
                return "obstacle.footprint point invalid";
            }
            const double dx = point["x"].get<double>() - center_x;
            const double dy = point["y"].get<double>() - center_y;
            const double u = dx * cos_yaw + dy * sin_yaw;
            const double v = -dx * sin_yaw + dy * cos_yaw;
            if (std::fabs(std::fabs(u) - 0.5 * length) > 1e-3 ||
                std::fabs(std::fabs(v) - 0.5 * width) > 1e-3) {
                return "obstacle.footprint does not match pose + dimensions";
            }
        }

        const nlohmann::json& corners = obstacle["bbox_corners"];
        for (const char* key : {"x", "y", "z"}) {
            if (!corners.contains(key) || !corners[key].is_array() || corners[key].size() != 8) {
                return std::string("obstacle.bbox_corners.") + key + " must have 8 values";
            }
        }
        for (std::size_t index = 0; index < 8; ++index) {
            if (std::fabs(corners["x"][index].get<double>() - footprint[index % 4]["x"].get<double>()) >
                    1e-3 ||
                std::fabs(corners["y"][index].get<double>() - footprint[index % 4]["y"].get<double>()) >
                    1e-3) {
                return "obstacle.bbox_corners xy inconsistent with footprint";
            }
        }
        for (std::size_t index = 0; index < 4; ++index) {
            if (std::fabs(corners["z"][index].get<double>() - (center_z - 0.5 * height)) > 1e-3 ||
                std::fabs(corners["z"][index + 4].get<double>() - (center_z + 0.5 * height)) >
                    1e-3) {
                return "obstacle.bbox_corners z inconsistent with pose + dimensions";
            }
        }

        const nlohmann::json& centroid = obstacle["centroid"];
        for (const char* key : {"x", "y", "z"}) {
            if (!centroid.contains(key) || !centroid[key].is_number()) {
                return std::string("obstacle.centroid.") + key + " invalid";
            }
        }
        const double radius = 0.5 * std::sqrt(length * length + width * width);
        if (!obstacle["radius"].is_number() ||
            std::fabs(obstacle["radius"].get<double>() - radius) > 1e-3 * std::max(1.0, radius)) {
            return "obstacle.radius != half diagonal of dimensions.x/y";
        }

        const nlohmann::json& quality = obstacle["quality"];
        for (const char* key : {"point_count", "fill_ratio", "score", "status", "flags"}) {
            if (!quality.contains(key)) {
                return std::string("obstacle.quality.") + key + " missing";
            }
        }
        if (!quality["point_count"].is_number_integer() ||
            quality["point_count"].get<long long>() < 0) {
            return "obstacle.quality.point_count invalid";
        }
        for (const char* key : {"fill_ratio", "score"}) {
            if (!quality[key].is_number() || quality[key].get<double>() < 0.0 ||
                quality[key].get<double>() > 1.0) {
                return std::string("obstacle.quality.") + key + " outside [0, 1]";
            }
        }
        if (!quality["flags"].is_array()) {
            return "obstacle.quality.flags is not an array";
        }
        for (const nlohmann::json& flag : quality["flags"]) {
            if (!flag.is_string()) {
                return "obstacle.quality.flags contains a non-string";
            }
        }
        const std::string status = quality["status"].get<std::string>();
        if (status != "valid" && status != "degraded") {
            return "obstacle.quality.status invalid: " + status;
        }
        const bool expect_valid = quality["flags"].empty();
        if ((status == "valid") != expect_valid) {
            return "obstacle.quality.status inconsistent with flags";
        }
    }
    return std::string();
}

}  // namespace

int main(int argc, char** argv) {
    const std::string output_dir = argc > 1 ? argv[1] : "sink_output";
    Expectation expectation;

    for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        auto nextValue = [&i, argc, argv, &option]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "[obstacle_sink] Missing value for " << option << std::endl;
                std::exit(1);
            }
            return argv[++i];
        };
        if (option == "--expect-frames") {
            expectation.frames = std::atol(nextValue().c_str());
        } else if (option == "--expect-obstacles") {
            expectation.obstacles_per_frame = std::atol(nextValue().c_str());
        } else if (option == "--expect-frame-id") {
            expectation.frame_id = nextValue();
        } else if (option == "--expect-filtered-small") {
            expectation.filtered_small = std::atol(nextValue().c_str());
        } else if (option == "--expect-filtered-size") {
            expectation.filtered_size = std::atol(nextValue().c_str());
        } else if (option == "--expect-sparse") {
            expectation.sparse = std::atol(nextValue().c_str());
        } else if (option == "--expect-truncated") {
            expectation.truncated = std::atol(nextValue().c_str());
        } else if (option == "--expect-thin") {
            expectation.thin = std::atol(nextValue().c_str());
        } else if (option == "--max-avg-ms") {
            expectation.max_avg_ms = std::atof(nextValue().c_str());
        } else if (option == "--tol-pos") {
            expectation.tol_pos = std::atof(nextValue().c_str());
        } else if (option == "--tol-size") {
            expectation.tol_size = std::atof(nextValue().c_str());
        } else if (option == "--tol-yaw-deg") {
            expectation.tol_yaw_deg = std::atof(nextValue().c_str());
        } else if (option == "--expect-obstacle") {
            ExpectObstacle expect_obstacle;
            std::string error;
            if (!parseExpectObstacle(nextValue(), expect_obstacle, error)) {
                std::cerr << "[obstacle_sink] " << error << std::endl;
                return 1;
            }
            if (expect_obstacle.tol_pos < 0.0) {
                expect_obstacle.tol_pos = expectation.tol_pos;
            }
            if (expect_obstacle.tol_size < 0.0) {
                expect_obstacle.tol_size = expectation.tol_size;
            }
            if (expect_obstacle.tol_yaw_deg < 0.0) {
                expect_obstacle.tol_yaw_deg = expectation.tol_yaw_deg;
            }
            expectation.obstacles.push_back(expect_obstacle);
        } else {
            std::cerr << "[obstacle_sink] Unknown option: " << option << std::endl;
            return 1;
        }
    }

    std::error_code create_error;
    std::filesystem::create_directories(output_dir, create_error);
    std::ofstream obstacles_file(std::filesystem::path(output_dir) / "obstacle_list.jsonl",
                                 std::ios::binary);
    std::ofstream info_file(std::filesystem::path(output_dir) / "info.jsonl", std::ios::binary);
    if (!obstacles_file || !info_file) {
        std::cerr << "[obstacle_sink] Cannot write to " << output_dir << std::endl;
        return 1;
    }

    void* dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[obstacle_sink] Failed to initialize dora context" << std::endl;
        return 1;
    }

    Checker checker;
    std::size_t obstacle_frames = 0;
    std::size_t info_frames = 0;
    std::size_t structure_errors = 0;
    std::size_t obstacles_total = 0;
    std::vector<std::size_t> obstacles_per_frame;
    double obb_ms_sum = 0.0;
    double obb_ms_max = 0.0;
    double total_ms_sum = 0.0;
    double total_ms_max = 0.0;
    long long filtered_small_max = 0;
    long long filtered_size_max = 0;
    long long sparse_max = 0;
    long long truncated_max = 0;
    long long thin_max = 0;

    while (true) {
        void* event = dora_next_event(dora_context);
        if (event == nullptr) {
            std::cerr << "[obstacle_sink] Unexpected end of dora events" << std::endl;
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

            if (topic == kObstacleTopic) {
                ++obstacle_frames;
                nlohmann::json message;
                try {
                    message = nlohmann::json::parse(data, data + data_len);
                } catch (const std::exception& error) {
                    ++structure_errors;
                    checker.require(false, std::string("ObstacleList is valid JSON: ") + error.what());
                    free_dora_event(event);
                    continue;
                }

                std::string structure_error;
                try {
                    structure_error = checkStructure(message, expectation.frame_id);
                } catch (const std::exception& error) {
                    structure_error = std::string("exception: ") + error.what();
                }
                if (!structure_error.empty()) {
                    ++structure_errors;
                    checker.require(false, "ObstacleList structure: " + structure_error);
                }

                const std::size_t frame_obstacles = message.contains("obstacles") &&
                                                            message["obstacles"].is_array()
                                                        ? message["obstacles"].size()
                                                        : 0;
                obstacles_total += frame_obstacles;
                obstacles_per_frame.push_back(frame_obstacles);
                obstacles_file << message.dump() << '\n';
                obstacles_file.flush();

                // 逐目标真值比对（每帧都查，合成场景每帧数据相同）。
                // 结构校验没过时字段可能缺失/类型不对，跳过比值，避免再抛异常。
                for (const ExpectObstacle& expected : expectation.obstacles) {
                    if (!structure_error.empty()) {
                        break;
                    }
                    const nlohmann::json* match = nullptr;
                    for (const nlohmann::json& obstacle : message["obstacles"]) {
                        if (obstacle.value("cluster_id", -1) == expected.cluster_id) {
                            match = &obstacle;
                            break;
                        }
                    }
                    const std::string label = "obstacle " + std::to_string(expected.cluster_id);
                    if (match == nullptr) {
                        checker.require(false, label + " present");
                        continue;
                    }
                    const double x = (*match)["pose"]["position"]["x"].get<double>();
                    const double y = (*match)["pose"]["position"]["y"].get<double>();
                    const double z = (*match)["pose"]["position"]["z"].get<double>();
                    const double distance =
                        std::sqrt((x - expected.x) * (x - expected.x) +
                                  (y - expected.y) * (y - expected.y) +
                                  (z - expected.z) * (z - expected.z));
                    checker.require(distance <= expected.tol_pos,
                                    label + " position error " + std::to_string(distance) +
                                        " m <= " + std::to_string(expected.tol_pos));
                    const double length = (*match)["dimensions"]["x"].get<double>();
                    const double width = (*match)["dimensions"]["y"].get<double>();
                    const double height = (*match)["dimensions"]["z"].get<double>();
                    checker.require(std::fabs(length - expected.length) <= expected.tol_size,
                                    label + " length error " + std::to_string(std::fabs(length - expected.length)) +
                                        " m <= " + std::to_string(expected.tol_size));
                    checker.require(std::fabs(width - expected.width) <= expected.tol_size,
                                    label + " width error " + std::to_string(std::fabs(width - expected.width)) +
                                        " m <= " + std::to_string(expected.tol_size));
                    checker.require(std::fabs(height - expected.height) <= expected.tol_size,
                                    label + " height error " + std::to_string(std::fabs(height - expected.height)) +
                                        " m <= " + std::to_string(expected.tol_size));
                    const double yaw = (*match)["pose"]["yaw"].get<double>();
                    const double yaw_error = yawDifferenceDegrees(yaw, expected.yaw_deg);
                    checker.require(yaw_error <= expected.tol_yaw_deg,
                                    label + " yaw error " + std::to_string(yaw_error) +
                                        " deg <= " + std::to_string(expected.tol_yaw_deg));
                    if (expected.has_status) {
                        const std::string status =
                            (*match)["quality"]["status"].get<std::string>();
                        checker.require(status == expected.status,
                                        label + " quality.status == " + expected.status +
                                            " (got " + status + ")");
                    }
                }

                std::cout << "[obstacle_sink] obstacles frame " << obstacle_frames
                          << " obstacles=" << frame_obstacles << " bytes=" << data_len
                          << std::endl;
            } else if (topic == kInfoTopic) {
                ++info_frames;
                try {
                    const nlohmann::json info = nlohmann::json::parse(data, data + data_len);
                    const double obb_ms = info.value("obb_ms", 0.0);
                    const double total_ms = info.value("total_ms", 0.0);
                    obb_ms_sum += obb_ms;
                    obb_ms_max = std::max(obb_ms_max, obb_ms);
                    total_ms_sum += total_ms;
                    total_ms_max = std::max(total_ms_max, total_ms);
                    filtered_small_max = std::max<long long>(
                        filtered_small_max, info.value("filtered_small_clusters", 0LL));
                    filtered_size_max = std::max<long long>(
                        filtered_size_max, info.value("filtered_size_clusters", 0LL));
                    sparse_max = std::max<long long>(sparse_max, info.value("sparse", 0LL));
                    truncated_max = std::max<long long>(truncated_max, info.value("truncated", 0LL));
                    thin_max = std::max<long long>(thin_max, info.value("thin", 0LL));
                    info_file << info.dump() << '\n';
                    info_file.flush();
                } catch (const std::exception& error) {
                    checker.require(false, std::string("obstacle_bbox_info is valid JSON: ") +
                                               error.what());
                }
            }
        } else if (event_type == DoraEventType_Stop) {
            std::cout << "[obstacle_sink] Received stop event" << std::endl;
            free_dora_event(event);
            break;
        }
        free_dora_event(event);
    }

    free_dora_context(dora_context);

    const double obb_avg =
        info_frames == 0 ? 0.0 : obb_ms_sum / static_cast<double>(info_frames);
    const double total_avg =
        info_frames == 0 ? 0.0 : total_ms_sum / static_cast<double>(info_frames);

    std::cout << "[obstacle_sink] frames=" << obstacle_frames << " info_frames=" << info_frames
              << " obstacles_total=" << obstacles_total
              << " structure_errors=" << structure_errors << std::endl;
    std::cout << "[obstacle_sink] obb_ms avg=" << obb_avg << " max=" << obb_ms_max
              << " total_ms avg=" << total_avg << " max=" << total_ms_max << std::endl;
    std::cout << "[obstacle_sink] filter stats: filtered_small=" << filtered_small_max
              << " filtered_size=" << filtered_size_max << " sparse=" << sparse_max
              << " truncated=" << truncated_max << " thin=" << thin_max << std::endl;

    checker.require(structure_errors == 0,
                    "ObstacleList fields complete and geometrically consistent");
    if (!expectation.frame_id.empty()) {
        checker.require(obstacle_frames > 0, "ObstacleList published");
    }
    if (expectation.frames >= 0) {
        checker.require(obstacle_frames == static_cast<std::size_t>(expectation.frames),
                        "obstacle frames == " + std::to_string(expectation.frames));
    }
    if (expectation.obstacles_per_frame >= 0) {
        bool all_match = !obstacles_per_frame.empty();
        for (const std::size_t count : obstacles_per_frame) {
            all_match = all_match && count == static_cast<std::size_t>(expectation.obstacles_per_frame);
        }
        checker.require(all_match, "obstacles per frame == " +
                                       std::to_string(expectation.obstacles_per_frame));
    }
    if (expectation.filtered_small >= 0) {
        checker.require(filtered_small_max == expectation.filtered_small,
                        "filtered_small_clusters == " +
                            std::to_string(expectation.filtered_small));
    }
    if (expectation.filtered_size >= 0) {
        checker.require(filtered_size_max == expectation.filtered_size,
                        "filtered_size_clusters == " + std::to_string(expectation.filtered_size));
    }
    if (expectation.sparse >= 0) {
        checker.require(sparse_max == expectation.sparse,
                        "sparse obstacles == " + std::to_string(expectation.sparse));
    }
    if (expectation.truncated >= 0) {
        checker.require(truncated_max == expectation.truncated,
                        "truncated obstacles == " + std::to_string(expectation.truncated));
    }
    if (expectation.thin >= 0) {
        checker.require(thin_max == expectation.thin,
                        "thin obstacles == " + std::to_string(expectation.thin));
    }
    if (expectation.max_avg_ms > 0.0) {
        checker.require(info_frames > 0 && obb_avg <= expectation.max_avg_ms,
                        "obb_ms avg " + std::to_string(obb_avg) + " <= " +
                            std::to_string(expectation.max_avg_ms));
    }

    if (checker.passed()) {
        std::cout << "[obstacle_sink] RESULT: PASS" << std::endl;
        return 0;
    }
    std::cout << "[obstacle_sink] RESULT: FAIL" << std::endl;
    return 1;
}
