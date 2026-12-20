#include "scenario.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>

namespace example {
namespace {
std::ofstream output(const std::filesystem::path &p) {
    std::ofstream f;
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.open(p);
    f.precision(12);
    return f;
}
Json verify(const Cloud &cloud, const Scenario &s, int seq, std::ostream *csv) {
    require(cloud.height == 2 && cloud.width == unsigned(s.n / 2), "organized shape");
    double sum = 0, raw_sum = 0, worst = 0, raw_max = 0;
    for (int i = 0; i < s.n; ++i) {
        auto p = wall(i, s.n);
        float v[4];
        std::memcpy(v, cloud.points.data() + i * 16, 16);
        require(v[3] == float(i), "order or intensity");
        double phase = s.rate(seq) * p.offset * 1e-9;
        float x = float(cos(phase) * p.x + sin(phase) * p.y),
              y = float(cos(phase) * p.y - sin(phase) * p.x);
        double raw = hypot(x - p.x, y - p.y);
        double err = std::hypot(v[0] - p.x, v[1] - p.y, v[2] - p.z);
        require(std::isfinite(err), "invalid point");
        sum += err * err;
        raw_sum += raw * raw;
        worst = std::max(worst, err);
        raw_max = std::max(raw_max, raw);
        if (csv)
            *csv << p.x << "," << p.y << "," << x << "," << y << "," << v[0] << "," << v[1] << "\n";
    }
    double before = sqrt(raw_sum / s.n), after = sqrt(sum / s.n);
    require(after <= 1e-4 && worst < 1e-4, "absolute error");
    if (s.rate(seq) != 0)
        require(before > 0.1 && after <= before * .01, "rotation regression");
    else
        require(before <= 1e-6, "static baseline");
    return {{"seq", seq},
            {"deg_s", s.rate(seq) * 90 / speed},
            {"n", s.n},
            {"rmse_before", before},
            {"rmse_after", after},
            {"max_before", raw_max},
            {"max_after", worst},
            {"improvement", s.rate(seq) ? 1 - after / before : 0.}};
}
} // namespace
void check(Stream stream, const Scenario &s) {
    auto dir = std::getenv("DISTORTION_EVIDENCE_DIR");
    std::filesystem::path path = dir ? dir : "";
    std::optional<std::ofstream> log;
    if (dir)
        log = output(path / (s.name + ".jsonl"));
    int diag = 0, clouds = 0, missing = 0;
    bool summary = false;
    std::set<int> seen, ok;
    std::vector<Json> timings, metrics;
    for (;;) {
        auto event = stream.next(stream.clock() + 10000 * ms);
        auto kind = event.kind;
        if (kind == DoraEventType::AllInputsClosed)
            break;
        require(kind == DoraEventType::Input, "unexpected event or timeout");
        auto &in = event.input.value();
        auto &m = *in.meta;
        auto str = [&](const char *key) { return std::string(m.get_str(key)); };
        require(str("source") == "dora-lidar-distortion" && str("validity") == "ok" &&
                    m.get_int("stamp_ns") > 0,
                "header");
        if (in.port == "cloud") {
            auto seq = m.get_int("original_header_seq");
            require(seq >= int(s.missing) && seq < s.total && seen.insert(seq).second,
                    "bad or duplicate cloud");
            require(m.get_int("stamp_ns") == start(seq) && m.get_int("header_seq") == clouds++ &&
                        str("frame_id") == "rslidar" && str("original_source") == "scan" &&
                        str("imu_source") == "gyro" && str("distortion_reference") == "start" &&
                        m.get_int("distortion_version") == 1,
                    "cloud metadata");
            std::optional<std::ofstream> csv;
            if (dir && seq == 0 && !s.bench)
                csv = output(path / "rotation.csv");
            auto metric = verify(decode(*in.data, 67108864), s, seq, csv ? &*csv : nullptr);
            metrics.push_back(metric);
            if (!s.bench)
                std::cout << metric.dump() << std::endl;
            continue;
        }
        require(!summary && in.port == "diag" && str("frame_id") == "none" &&
                    m.get_int("version") == 1 && m.get_int("header_seq") == diag++ &&
                    in.data->type_id() == arrow::Type::UINT8 && !in.data->null_count(),
                "diag header");
        auto p = static_cast<arrow::UInt8Array &>(*in.data).raw_values();
        auto j = Json::parse(p, p + in.data->length());
        if (log)
            *log << j.dump() << "\n";
        require(j.at("version") == 1, "diag version");
        auto code = j.at("code");
        if (code == "periodic")
            continue;
        if (code == "summary") {
            require(j.at("success") == s.total - int(s.missing) &&
                        j.at("rejected") == int(s.missing) && j.at("timeouts") == int(s.missing) &&
                        j.at("pending") == 0,
                    "summary counts");
            summary = true;
            continue;
        }
        int seq = j.at("header_seq");
        require(seq >= 0 && seq < s.total && j.at("source") == "scan" &&
                    j.at("stamp_ns") == start(seq) && j.at("frame_id") == "rslidar",
                "diagnostic key");
        if (code == "missing_point_time") {
            require(s.missing && seq == 0 && j.at("timeout") == true && j.at("wait_ns") >= 200 * ms,
                    "missing timeout");
            ++missing;
            continue;
        }
        require(code == "ok" && ok.insert(seq).second && j.at("imu_left_ns") == start(seq) &&
                    j.at("imu_right_ns") == start(seq) + 100 * ms && j.at("invalid_xyz") == 0,
                "unexpected diagnostic");
        if (s.bench && seq >= warmup) {
            require(j.at("core_ns") > 0 && j.at("processing_ns") >= j.at("core_ns") &&
                        j.at("imu_wait_ns") <= j.at("wait_ns"),
                    "inconsistent timing");
            timings.push_back(j);
        }
    }
    require(summary && seen == ok && int(seen.size()) == s.total - int(s.missing) &&
                missing == int(s.missing),
            "incomplete flow");
    if (s.bench) {
        require(timings.size() == measured, "benchmark count");
        Json stats = {
            {"n", s.n}, {"warmup", warmup}, {"frames", measured}, {"imu_hz", 200}, {"threads", 1}};
        for (auto key : {"core_ns", "processing_ns", "wait_ns", "imu_wait_ns"}) {
            std::vector<Ns> v;
            for (auto &j : timings)
                v.push_back(j.at(key).get<Ns>());
            std::sort(v.begin(), v.end());
            stats[key] = {{"p50", v.at(49)}, {"p95", v.at(94)}, {"max", v.back()}};
        }
        std::cout << stats.dump() << std::endl;
        if (dir)
            output(path / "latency.json") << stats.dump(2) << std::endl;
    }
    std::cout << "verified clouds=" << clouds << " missing=" << missing << " summary=1"
              << std::endl;
    if (dir) {
        if (log)
            log->close();
        output(path / (s.name + "-metrics.json")) << Json(metrics).dump(2) << std::endl;
        output(path / (s.name + ".yml.ok"))
            << "verified " << clouds << " clouds, " << missing << " missing" << std::endl;
    }
}
} // namespace example
