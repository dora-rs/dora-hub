#include "scenario.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>

using namespace example;
using namespace std::chrono_literals;
namespace {
void source(DoraNode &node, const Scenario &s) {
    for (int seq = 0; seq < s.total; ++seq) {
        Key k{"scan", "rslidar", start(seq), seq};
        double w = s.rate(seq);
        Cloud cloud{uint32_t(s.n / 2), 2, std::vector<uint8_t>(16 * s.n)};
        arrow::Int64Builder offsets;
        for (int i = 0; i < s.n; ++i) {
            auto p = wall(i, s.n);
            double angle = -w * p.offset * 1e-9;
            float raw[]{float(p.x * cos(angle) - p.y * sin(angle)),
                        float(p.x * sin(angle) + p.y * cos(angle)), float(p.z), float(i)};
            std::memcpy(cloud.points.data() + 16 * i, raw, 16);
            require(offsets.Append(p.offset).ok(), "offset allocation");
        }
        auto gyro = [&](int j) {
            double imu[] = {0, 0, w, 0, 0, 9.81};
            send(node, "imu", bytes(reinterpret_cast<uint8_t *>(imu), 48),
                 header({"gyro", "imu_link", k.stamp + j * 5 * ms, seq * 21 + j}));
        };
        for (int j = 0; j < (s.bench ? 20 : 21); ++j)
            gyro(j);
        send(node, "cloud", encode(cloud), header(k));
        if (s.missing && seq == 0) {
            std::this_thread::sleep_for(600ms);
            continue;
        }

        auto m = header(k);
        m->set_int("point_time_version", 1);
        auto times = offsets.Finish();
        require(times.ok(), "offsets");
        send(node, "point_time", *times, std::move(m));
        if (s.bench) {
            // Withhold the exact end sample until both frame components are in flight.
            std::this_thread::sleep_for(10ms);
            gyro(20);
            if (seq + 1 < s.total)
                std::this_thread::sleep_for(65ms);
        }
    }
}
} // namespace
int main(int argc, char **argv) try {
    require(argc == 3, "expected role and scenario");
    auto node = init_dora_node();
    Scenario scenario(argv[2]);
    if (std::string(argv[1]) == "source")
        source(node, scenario);
    else if (std::string(argv[1]) == "check")
        check(sdk_stream(node), scenario);
    else
        throw std::invalid_argument("role");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "distortion-example: " << e.what() << std::endl;
    return 1;
}
