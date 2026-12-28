#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

extern "C" {
#include "node_api.h"
}

#include "point_cloud_filter/pointcloud_codec.hpp"

// 输出汇与 dora 内验收节点：
// 1) 把 filter_stats 逐帧写入 frames.jsonl，并汇总每个滤波阶段的丢弃点数；
// 2) 把 filtered_pointcloud 逐帧解码，核对帧数、每帧点数与统计里的 kept 一致；
// 3) 用带特征真值的输入点云计算有效特征保留率（真值点在有输出的容差内即视为保留）；
// 4) 统计端到端输出频率（Hz）与节点处理时延；
// 最后打印 RESULT: PASS|FAIL。
//
// 用法：filter_sink <out_dir> [--expect-frames N] [--expect-accepted-frames N]
//                       [--scenario <input.pcd>] [--truth <truth.json>]
//                       [--min-retention R] [--retention-tol M]
//                       [--min-rate-hz HZ] [--max-avg-ms MS]
//                       [--min-dropped-crop-box N] [--min-dropped-ring-outlier N]
//                       [--min-dropped-voxel-grid N] [--min-dropped-temporal N]
namespace {

constexpr const char* kFilteredTopic = "filtered_pointcloud";
constexpr const char* kStatsTopic = "filter_stats";

struct Expectation {
    long expect_frames{-1};
    long expect_accepted_frames{-1};
    double min_retention{0.90};
    double retention_tolerance{0.0};  ///< 0 = 用真值文件里的 tolerance_m
    double min_rate_hz{0.0};
    double max_avg_ms{0.0};
    std::string scenario_path;
    std::string truth_path;
    std::map<std::string, long> min_dropped_by_stage;
};

struct ObjectTruth {
    std::string id;
    std::size_t index_start{0};
    std::size_t index_end{0};  ///< 开区间
};

struct Truth {
    std::string source;
    double tolerance_m{0.5};
    std::vector<ObjectTruth> objects;
    std::vector<ObjectTruth> excluded;  ///< 必须被丢弃的结构（盒外/地下）
    bool has_noise{false};
    ObjectTruth noise;
    double max_noise_retention{0.05};
};

std::vector<ObjectTruth> parseObjects(const nlohmann::json& json_truth, const char* key) {
    std::vector<ObjectTruth> entries;
    if (!json_truth.contains(key)) {
        return entries;
    }
    for (const nlohmann::json& object : json_truth.at(key)) {
        ObjectTruth entry;
        entry.id = object.at("id").get<std::string>();
        entry.index_start = object.at("index_start").get<std::size_t>();
        entry.index_end = object.at("index_end").get<std::size_t>();
        entries.push_back(entry);
    }
    return entries;
}

struct FrameRecord {
    long index{0};
    double timestamp{0.0};
    bool accepted{false};
    long input{0};
    long kept{0};
    long dropped{0};
    std::map<std::string, long> dropped_by_stage;
    double filter_ms{0.0};
    double processing_ms{0.0};
    long cloud_points{-1};
};

bool loadTruth(const std::string& path, Truth& truth, std::string& error) {
    std::ifstream file(path);
    if (!file) {
        error = "cannot open " + path;
        return false;
    }
    try {
        nlohmann::json json_truth;
        file >> json_truth;
        truth.source = json_truth.value("source", std::string{});
        truth.tolerance_m = json_truth.value("tolerance_m", truth.tolerance_m);
        truth.max_noise_retention =
            json_truth.value("max_noise_retention", truth.max_noise_retention);
        truth.objects = parseObjects(json_truth, "objects");
        truth.excluded = parseObjects(json_truth, "excluded");
        truth.has_noise = json_truth.contains("noise");
        if (truth.has_noise) {
            truth.noise.id = "noise";
            truth.noise.index_start = json_truth.at("noise").at("index_start").get<std::size_t>();
            truth.noise.index_end = json_truth.at("noise").at("index_end").get<std::size_t>();
        }
    } catch (const std::exception& exception) {
        error = std::string("invalid truth JSON: ") + exception.what();
        return false;
    }
    if (truth.objects.empty()) {
        error = "truth JSON lists no objects";
        return false;
    }
    // 生成器里某个结构如果一发都没打中，索引区间会是空的，直接从真值里剔掉。
    auto drop_empty = [](std::vector<ObjectTruth>& entries) {
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [](const ObjectTruth& entry) {
                                         return entry.index_end <= entry.index_start;
                                     }),
                      entries.end());
    };
    drop_empty(truth.objects);
    drop_empty(truth.excluded);
    if (truth.objects.empty()) {
        error = "truth JSON lists no non-empty objects";
        return false;
    }
    return true;
}

/// 把输出点云按容差大小分格，便于对真值点做精确最近邻判定。
class PointGrid {
public:
    PointGrid(const std::vector<point_cloud_filter::PointXYZI>& points, double cell)
        : points_(points), cell_(cell) {
        for (std::size_t i = 0; i < points_.size(); ++i) {
            cells_[key(cellIndex(points_[i].x), cellIndex(points_[i].y),
                       cellIndex(points_[i].z))]
                .push_back(i);
        }
    }

    /// 返回与 (x, y, z) 距离最近的点距，超出容差半径时返回 double 上限。
    double nearestDistance(double x, double y, double z) const {
        const long cell_x = cellIndex(x);
        const long cell_y = cellIndex(y);
        const long cell_z = cellIndex(z);
        double best = 1e30;
        for (long dx = -1; dx <= 1; ++dx) {
            for (long dy = -1; dy <= 1; ++dy) {
                for (long dz = -1; dz <= 1; ++dz) {
                    const auto found =
                        cells_.find(key(cell_x + dx, cell_y + dy, cell_z + dz));
                    if (found == cells_.end()) {
                        continue;
                    }
                    for (const std::size_t index : found->second) {
                        const point_cloud_filter::PointXYZI& point = points_[index];
                        const double distance =
                            std::sqrt((point.x - x) * (point.x - x) +
                                      (point.y - y) * (point.y - y) +
                                      (point.z - z) * (point.z - z));
                        best = std::min(best, distance);
                    }
                }
            }
        }
        return best;
    }

private:
    long cellIndex(double value) const {
        return static_cast<long>(std::floor(value / cell_));
    }

    static std::uint64_t key(long cell_x, long cell_y, long cell_z) {
        // 每轴 21 bit，偏移到非负区间；超出范围的值被夹到边界（真值点云远小于该范围）。
        auto code = [](long value) {
            constexpr long kOffset = 1L << 20;
            constexpr long kMax = (1L << 21) - 1;
            long shifted = value + kOffset;
            shifted = std::max(0L, std::min(kMax, shifted));
            return static_cast<std::uint64_t>(shifted);
        };
        return (code(cell_x) << 42) | (code(cell_y) << 21) | code(cell_z);
    }

    const std::vector<point_cloud_filter::PointXYZI>& points_;
    double cell_;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> cells_;
};

struct RetentionResult {
    bool evaluated{false};
    double tolerance_m{0.0};
    std::size_t feature_points{0};
    std::size_t retained{0};
    std::vector<std::pair<std::string, double>> per_object;  // (id, retention)
    std::size_t excluded_points{0};
    std::size_t excluded_retained{0};
    std::vector<std::pair<std::string, double>> per_excluded;
    std::size_t noise_points{0};
    std::size_t noise_retained{0};
};

bool evaluateRetention(const std::string& scenario_path, const Truth& truth,
                       const std::vector<point_cloud_filter::PointXYZI>& output,
                       double tolerance_override, RetentionResult& result,
                       std::string& error) {
    std::ifstream file(scenario_path, std::ios::binary);
    if (!file) {
        error = "cannot open " + scenario_path;
        return false;
    }
    point_cloud_filter::PointCloudFrame frame;
    if (!point_cloud_filter::loadPcd(file, 0.0, "lidar", frame, error)) {
        error = "cannot load " + scenario_path + ": " + error;
        return false;
    }

    result.evaluated = true;
    result.tolerance_m = tolerance_override > 0.0 ? tolerance_override : truth.tolerance_m;
    if (!(result.tolerance_m > 0.0)) {
        error = "retention tolerance must be > 0";
        return false;
    }

    const PointGrid grid(output, result.tolerance_m);
    // 返回 {保留点数, 该区间点数}；真值点在有容差内输出点时算作保留。
    auto measure = [&](const ObjectTruth& object, std::size_t& retained,
                       std::size_t& total) -> bool {
        if (object.index_end > frame.points.size()) {
            error = "truth object " + object.id + " range exceeds the scenario point count (" +
                    std::to_string(frame.points.size()) + ")";
            return false;
        }
        retained = 0;
        total = object.index_end - object.index_start;
        for (std::size_t i = object.index_start; i < object.index_end; ++i) {
            const point_cloud_filter::PointXYZI& point = frame.points[i];
            if (grid.nearestDistance(point.x, point.y, point.z) <= result.tolerance_m) {
                ++retained;
            }
        }
        return true;
    };

    std::size_t retained_total = 0;
    std::size_t feature_total = 0;
    for (const ObjectTruth& object : truth.objects) {
        std::size_t retained = 0;
        std::size_t total = 0;
        if (!measure(object, retained, total)) {
            return false;
        }
        result.per_object.emplace_back(
            object.id, static_cast<double>(retained) / static_cast<double>(total));
        retained_total += retained;
        feature_total += total;
    }
    result.feature_points = feature_total;
    result.retained = retained_total;

    for (const ObjectTruth& object : truth.excluded) {
        std::size_t retained = 0;
        std::size_t total = 0;
        if (!measure(object, retained, total)) {
            return false;
        }
        result.per_excluded.emplace_back(
            object.id, static_cast<double>(retained) / static_cast<double>(total));
        result.excluded_retained += retained;
        result.excluded_points += total;
    }

    if (truth.has_noise) {
        std::size_t retained = 0;
        std::size_t total = 0;
        if (!measure(truth.noise, retained, total)) {
            return false;
        }
        result.noise_retained = retained;
        result.noise_points = total;
    }
    return true;
}

bool isOption(const std::string& option) {
    return option == "--expect-frames" || option == "--expect-accepted-frames" ||
           option == "--min-retention" || option == "--retention-tol" ||
           option == "--min-rate-hz" || option == "--max-avg-ms" ||
           option == "--scenario" || option == "--truth" ||
           option == "--min-dropped-crop-box" || option == "--min-dropped-ring-outlier" ||
           option == "--min-dropped-voxel-grid" || option == "--min-dropped-temporal";
}

void printUsage() {
    std::cout << "usage: filter_sink <out_dir> [--expect-frames N] [--expect-accepted-frames N]\n"
                 "                   [--scenario <input.pcd>] [--truth <truth.json>]\n"
                 "                   [--min-retention R] [--retention-tol M]\n"
                 "                   [--min-rate-hz HZ] [--max-avg-ms MS]\n"
                 "                   [--min-dropped-crop-box N] [--min-dropped-ring-outlier N]\n"
                 "                   [--min-dropped-voxel-grid N] [--min-dropped-temporal N]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string output_dir = "sink_output";
    Expectation expectation;
    int argument = 1;
    if (argument < argc && argv[argument][0] != '-') {
        output_dir = argv[argument];
        ++argument;
    }
    for (; argument < argc; argument += 2) {
        const std::string option = argv[argument];
        if (!isOption(option) || argument + 1 >= argc) {
            std::cerr << "[filter_sink] Unknown or incomplete option: " << option << std::endl;
            printUsage();
            return 1;
        }
        const std::string value = argv[argument + 1];
        if (option == "--expect-frames") {
            expectation.expect_frames = std::atol(value.c_str());
        } else if (option == "--expect-accepted-frames") {
            expectation.expect_accepted_frames = std::atol(value.c_str());
        } else if (option == "--min-retention") {
            expectation.min_retention = std::atof(value.c_str());
        } else if (option == "--retention-tol") {
            expectation.retention_tolerance = std::atof(value.c_str());
        } else if (option == "--min-rate-hz") {
            expectation.min_rate_hz = std::atof(value.c_str());
        } else if (option == "--max-avg-ms") {
            expectation.max_avg_ms = std::atof(value.c_str());
        } else if (option == "--scenario") {
            expectation.scenario_path = value;
        } else if (option == "--truth") {
            expectation.truth_path = value;
        } else if (option == "--min-dropped-crop-box") {
            expectation.min_dropped_by_stage["crop_box"] = std::atol(value.c_str());
        } else if (option == "--min-dropped-ring-outlier") {
            expectation.min_dropped_by_stage["ring_outlier"] = std::atol(value.c_str());
        } else if (option == "--min-dropped-voxel-grid") {
            expectation.min_dropped_by_stage["voxel_grid"] = std::atol(value.c_str());
        } else if (option == "--min-dropped-temporal") {
            expectation.min_dropped_by_stage["temporal"] = std::atol(value.c_str());
        }
    }

    std::error_code create_error;
    std::filesystem::create_directories(output_dir, create_error);
    std::ofstream frames_file(std::filesystem::path(output_dir) / "frames.jsonl",
                              std::ios::binary);
    if (!frames_file) {
        std::cerr << "[filter_sink] Cannot write to " << output_dir << std::endl;
        return 1;
    }

    void* dora_context = init_dora_context_from_env();
    if (dora_context == nullptr) {
        std::cerr << "[filter_sink] Failed to initialize dora context" << std::endl;
        return 1;
    }

    std::vector<FrameRecord> records;
    std::vector<long> cloud_points;
    std::vector<std::chrono::steady_clock::time_point> cloud_arrivals;
    std::vector<point_cloud_filter::PointXYZI> last_cloud;
    long cloud_decode_errors = 0;
    long invalid_stats = 0;

    while (true) {
        void* event = dora_next_event(dora_context);
        if (event == nullptr) {
            std::cerr << "[filter_sink] Unexpected end of dora events" << std::endl;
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

            if (topic == kStatsTopic) {
                try {
                    const nlohmann::json stats = nlohmann::json::parse(data, data + data_len);
                    FrameRecord record;
                    record.index = stats.at("frame").at("index").get<long>();
                    record.accepted = stats.at("frame").at("accepted").get<bool>();
                    record.timestamp = stats.at("header").at("timestamp").get<double>();
                    record.input = stats.at("counts").at("input").get<long>();
                    record.kept = stats.at("counts").at("kept").get<long>();
                    record.dropped = stats.at("counts").at("dropped").get<long>();
                    for (const auto& item :
                         stats.at("counts").at("dropped_by_stage").items()) {
                        record.dropped_by_stage[item.key()] = item.value().get<long>();
                    }
                    record.filter_ms = stats.at("latency_ms").at("filter").get<double>();
                    record.processing_ms =
                        stats.at("latency_ms").at("processing").get<double>();
                    frames_file << stats.dump() << '\n';
                    frames_file.flush();
                    records.push_back(record);
                    std::cout << "[filter_sink] stats frame " << record.index
                              << " accepted=" << (record.accepted ? 1 : 0)
                              << " input=" << record.input << " kept=" << record.kept
                              << " dropped=" << record.dropped << " processing_ms="
                              << record.processing_ms << std::endl;
                } catch (const std::exception& exception) {
                    ++invalid_stats;
                    std::cerr << "[filter_sink] Invalid filter_stats JSON: " << exception.what()
                              << std::endl;
                }
            } else if (topic == kFilteredTopic) {
                point_cloud_filter::PointCloudFrame frame;
                frame.header.frame_id = "lidar";
                cloud_arrivals.push_back(std::chrono::steady_clock::now());
                if (!point_cloud_filter::decodeXyzi(data, data_len, frame)) {
                    ++cloud_decode_errors;
                    std::cerr << "[filter_sink] Invalid filtered point cloud" << std::endl;
                } else {
                    cloud_points.push_back(static_cast<long>(frame.points.size()));
                    if (!frame.points.empty()) {
                        last_cloud = frame.points;
                    }
                }
            }
        } else if (event_type == DoraEventType_Stop) {
            std::cout << "[filter_sink] Received stop event" << std::endl;
            free_dora_event(event);
            break;
        }
        free_dora_event(event);
    }

    free_dora_context(dora_context);

    bool passed = true;
    auto check = [&passed](bool condition, const std::string& description) {
        std::cout << "[filter_sink] " << (condition ? "PASS " : "FAIL ") << description
                  << std::endl;
        if (!condition) {
            passed = false;
        }
    };

    // ── 汇总 ─────────────────────────────────────────────────
    long accepted_frames = 0;
    long total_input = 0;
    long total_kept = 0;
    double processing_ms_sum = 0.0;
    std::map<std::string, long> total_dropped_by_stage;
    for (const FrameRecord& record : records) {
        accepted_frames += record.accepted ? 1 : 0;
        total_input += record.input;
        total_kept += record.kept;
        processing_ms_sum += record.processing_ms;
        for (const auto& item : record.dropped_by_stage) {
            total_dropped_by_stage[item.first] += item.second;
        }
    }

    std::cout << "[filter_sink] stat_frames=" << records.size()
              << " accepted_frames=" << accepted_frames
              << " dropped_frames=" << (static_cast<long>(records.size()) - accepted_frames)
              << " cloud_frames=" << cloud_points.size()
              << " invalid_stats=" << invalid_stats
              << " cloud_decode_errors=" << cloud_decode_errors << std::endl;
    std::cout << "[filter_sink] points input=" << total_input << " kept=" << total_kept
              << " dropped=" << (total_input - total_kept) << std::endl;
    std::cout << "[filter_sink] dropped_by_stage:";
    for (const auto& item : total_dropped_by_stage) {
        std::cout << ' ' << item.first << '=' << item.second;
    }
    std::cout << std::endl;

    // ── 帧数与逐帧一致性 ─────────────────────────────────────
    if (expectation.expect_frames >= 0) {
        check(records.size() == static_cast<std::size_t>(expectation.expect_frames),
              "stat frames == " + std::to_string(expectation.expect_frames));
    }
    if (expectation.expect_accepted_frames >= 0) {
        check(accepted_frames == expectation.expect_accepted_frames,
              "accepted frames == " + std::to_string(expectation.expect_accepted_frames));
    }
    check(cloud_points.size() == records.size(), "one filtered cloud per stats frame");
    check(cloud_decode_errors == 0 && invalid_stats == 0,
          "all messages decoded (" + std::to_string(cloud_decode_errors) + " bad clouds, " +
              std::to_string(invalid_stats) + " bad stats)");

    bool accounting_ok = !records.empty();
    for (const FrameRecord& record : records) {
        long stage_sum = 0;
        for (const auto& item : record.dropped_by_stage) {
            stage_sum += item.second;
        }
        accounting_ok = accounting_ok && record.kept + record.dropped == record.input &&
                        stage_sum == record.dropped;
    }
    check(accounting_ok, "per-frame accounting: kept + dropped == input, sum(stages) == dropped");

    bool cloud_matches_stats = cloud_points.size() == records.size();
    for (std::size_t i = 0; cloud_matches_stats && i < records.size(); ++i) {
        cloud_matches_stats = cloud_points[i] == records[i].kept;
    }
    check(cloud_matches_stats, "filtered cloud point count == stats kept for every frame");

    for (const auto& expectation_item : expectation.min_dropped_by_stage) {
        const long dropped = total_dropped_by_stage[expectation_item.first];
        check(dropped >= expectation_item.second,
              expectation_item.first + " dropped >= " + std::to_string(expectation_item.second) +
                  " (actual " + std::to_string(dropped) + ")");
    }

    // ── 端到端输出频率 ───────────────────────────────────────
    double measured_rate_hz = 0.0;
    if (cloud_arrivals.size() >= 2) {
        const double span_s =
            std::chrono::duration<double>(cloud_arrivals.back() - cloud_arrivals.front()).count();
        if (span_s > 0.0) {
            measured_rate_hz =
                static_cast<double>(cloud_arrivals.size() - 1) / span_s;
        }
    }
    std::cout << "[filter_sink] output_rate_hz=" << measured_rate_hz
              << " (frames=" << cloud_arrivals.size() << ")" << std::endl;
    if (expectation.min_rate_hz > 0.0) {
        check(measured_rate_hz >= expectation.min_rate_hz,
              "output rate >= " + std::to_string(expectation.min_rate_hz) + " Hz (actual " +
                  std::to_string(measured_rate_hz) + " Hz)");
    }

    const double average_processing_ms =
        records.empty() ? 0.0 : processing_ms_sum / static_cast<double>(records.size());
    std::cout << "[filter_sink] processing_ms avg=" << average_processing_ms << std::endl;
    if (expectation.max_avg_ms > 0.0) {
        check(average_processing_ms <= expectation.max_avg_ms,
              "average processing_ms <= " + std::to_string(expectation.max_avg_ms) +
                  " (actual " + std::to_string(average_processing_ms) + " ms)");
    }

    // ── 有效特征保留率 ───────────────────────────────────────
    nlohmann::json summary;
    summary["stat_frames"] = records.size();
    summary["accepted_frames"] = accepted_frames;
    summary["cloud_frames"] = cloud_points.size();
    summary["points"] = {{"input", total_input}, {"kept", total_kept},
                         {"dropped", total_input - total_kept}};
    nlohmann::json dropped_json = nlohmann::json::object();
    for (const auto& item : total_dropped_by_stage) {
        dropped_json[item.first] = item.second;
    }
    summary["dropped_by_stage"] = dropped_json;
    summary["output_rate_hz"] = measured_rate_hz;
    summary["processing_ms_avg"] = average_processing_ms;

    if (!expectation.truth_path.empty() && !expectation.scenario_path.empty()) {
        Truth truth;
        std::string error;
        if (!loadTruth(expectation.truth_path, truth, error)) {
            std::cerr << "[filter_sink] " << error << std::endl;
            passed = false;
        } else {
            RetentionResult retention;
            if (!evaluateRetention(expectation.scenario_path, truth, last_cloud,
                                   expectation.retention_tolerance, retention, error)) {
                std::cerr << "[filter_sink] " << error << std::endl;
                passed = false;
            } else {
                const double overall =
                    retention.feature_points == 0
                        ? 0.0
                        : static_cast<double>(retention.retained) /
                              static_cast<double>(retention.feature_points);
                std::cout << "[filter_sink] retention overall=" << overall << " ("
                          << retention.retained << "/" << retention.feature_points
                          << ") tol=" << retention.tolerance_m << "m" << std::endl;
                nlohmann::json objects_json = nlohmann::json::object();
                for (const auto& object : retention.per_object) {
                    std::cout << "[filter_sink] retention object=" << object.first
                              << " value=" << object.second << std::endl;
                    objects_json[object.first] = object.second;
                }
                summary["retention"] = {{"overall", overall},
                                        {"feature_points", retention.feature_points},
                                        {"retained", retention.retained},
                                        {"tolerance_m", retention.tolerance_m},
                                        {"objects", objects_json}};
                check(overall >= expectation.min_retention,
                      "feature retention >= " + std::to_string(expectation.min_retention) +
                          " (actual " + std::to_string(overall) + ")");

                // 应被丢弃的结构（裁剪盒外 / 地下）：一个点都不该残留。
                for (const auto& object : retention.per_excluded) {
                    std::cout << "[filter_sink] excluded object=" << object.first
                              << " kept_ratio=" << object.second << std::endl;
                }
                std::cout << "[filter_sink] excluded_retained=" << retention.excluded_retained
                          << "/" << retention.excluded_points << std::endl;
                summary["excluded"] = {{"points", retention.excluded_points},
                                       {"retained", retention.excluded_retained}};
                if (retention.excluded_points > 0) {
                    check(retention.excluded_retained == 0,
                          "structures outside the filter box fully removed (" +
                              std::to_string(retention.excluded_retained) + " left)");
                }

                // 噪点：允许极小比例被保留（与真实目标相邻时 ring_outlier 会并入目标段）。
                if (retention.noise_points > 0) {
                    const double noise_retention =
                        static_cast<double>(retention.noise_retained) /
                        static_cast<double>(retention.noise_points);
                    std::cout << "[filter_sink] noise_retention=" << noise_retention << " ("
                              << retention.noise_retained << "/" << retention.noise_points
                              << ") max=" << truth.max_noise_retention << std::endl;
                    summary["noise"] = {{"points", retention.noise_points},
                                        {"retained", retention.noise_retained},
                                        {"retention", noise_retention}};
                    check(noise_retention <= truth.max_noise_retention,
                          "noise retention <= " + std::to_string(truth.max_noise_retention) +
                              " (actual " + std::to_string(noise_retention) + ")");
                }
            }
        }
    }

    summary["result"] = passed ? "PASS" : "FAIL";
    std::ofstream summary_file(std::filesystem::path(output_dir) / "summary.json",
                               std::ios::binary);
    if (summary_file) {
        summary_file << summary.dump(2) << '\n';
    }

    std::cout << "[filter_sink] RESULT: " << (passed ? "PASS" : "FAIL") << std::endl;
    return passed ? 0 : 1;
}
