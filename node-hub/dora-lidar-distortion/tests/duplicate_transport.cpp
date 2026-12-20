#include "stream.hpp"
#include <iostream>

int main() {
    Key k{"lidar", "laser", t0, 1};
    Config cfg{"laser", "imu"};
    for (bool cloud_first : {true, false}) {
        std::vector<Result> out;
        Queue q(cfg, [&](Result r) { out.push_back(std::move(r)); });
        auto cloud = encode(point());
        if (cloud_first)
            accept(q, {"cloud", header(k), cloud}, 1);
        else
            accept(q, time_input(k, ms), 1);
        auto bytes = q.retained();
        if (cloud_first)
            accept(q, {"cloud", header(k), cloud->Slice(1)}, 2);
        else
            accept(q, time_input(k, 0, 2), 2);
        CHECK(out.size() == 1);
        std::cout << out.back().code << " pending=" << q.pending() << std::endl;
        CHECK(out.back().code == "duplicate_input" && q.pending() == 1 && q.retained() == bytes);
        if (cloud_first)
            accept(q, time_input(k, ms), 3);
        else
            accept(q, {"cloud", header(k), cloud}, 3);
        accept(q, gyro(t0), 4);
        accept(q, gyro(t0 + ms), 5);
        CHECK(out.size() == 2 && out.back().code == "ok" && out.back().end == t0 + ms);
        near(*out.back().cloud, {10, 0, 0});
    }

    // Both components wait for IMU. Rejected duplicates must not change their clocks.
    cfg.bytes = 160;
    std::vector<Result> events;
    Queue q(cfg, [&](Result r) { events.push_back(std::move(r)); });
    auto a = encode(point());
    accept(q, {"cloud", header(k), a}, 1);
    accept(q, time_input(k, ms), 2);
    auto charge = q.retained();
    auto degraded = header(k);
    degraded->set_string("validity", "degraded");
    degraded->set_string("reason", "late");
    accept(q, {"cloud", std::move(degraded), a}, 3);
    accept(q, time_input(k, -1), 4);
    accept(q, time_input(k, 0, 2), 5);
    accept(q, {"cloud", header(k), encode(point(99))}, 6);
    accept(q, {"cloud", header(k), encode(Cloud{16, 1, std::vector<uint8_t>(256)})}, 7);
    auto wrong = header(k);
    wrong->set_int("point_time_version", 1);
    accept(q, {"point_time", std::move(wrong), a}, 8);
    CHECK(events.size() == 6 && q.retained() == charge && q.deadline(INT64_MAX) == 1 + cfg.wait);
    for (const auto &r : events)
        CHECK(r.code == "duplicate_input");
    CHECK(events[0].reason.find("late") != std::string::npos &&
          events[4].reason.find("queue_bytes") != std::string::npos);
    auto other = k;
    other.seq++;
    accept(q, time_input(other, 0, 2), 9);
    CHECK(events.back().code == "bad_point_time" && q.retained() == charge);
    auto missing = new_metadata();
    missing->set_int("stamp_ns", k.stamp);
    missing->set_int("header_seq", k.seq);
    missing->set_string("source", "lidar");
    accept(q, {"cloud", std::move(missing), a}, 10);
    CHECK(events.back().code == "bad_header" && q.retained() == charge);
    accept(q, gyro(t0), 11);
    accept(q, gyro(t0 + ms), 12);
    CHECK(events.size() == 9 && events.back().code == "ok");
    CHECK(events.back().wait == 11 && events.back().imu_wait == 10 && events.back().end == t0 + ms);
    near(*events.back().cloud, {10, 0, 0});
    CHECK(q.retained() == 64 && q.pending() == 0);
    ++other.seq;
    accept(q, time_input(other), 13);
    accept(q, {"cloud", header(other), a->Slice(1)}, 14);
    CHECK(events.back().code == "bad_cloud" && !q.pending());
    ++other.seq;
    accept(q, {"cloud", header(other), a}, 15);
    accept(q, {"cloud", header(other), a->Slice(1)}, cfg.wait + 15);
    CHECK(events.at(events.size() - 2).code == "missing_point_time" &&
          events.back().code == "late_or_duplicate");
    CHECK(!q.pending() && q.retained() == 64);

    Script s;
    s.input({"cloud", header(k), a});
    s.input({"cloud", header(k), a->Slice(1)});
    s.input(time_input(k));
    s.input(time_input(k, 0, 3));
    s.input(gyro(t0));
    s.add(Kind::AllInputsClosed);
    Capture out;
    run_node(s.stream(), cfg, out.sink());
    CHECK(out.clouds.size() == 1 && out.diag.size() == 4);
    auto &summary = out.diag.back();
    CHECK(summary.at("counts").at("duplicate_input") == 2 && summary.at("rejected") == 0 &&
          summary.at("timeouts") == 0);

    // An unreliable frame name never enters the bounded history, even on replay.
    auto malformed = k;
    malformed.frame = "bad frame";
    for (int j = 0; j < 2; ++j) {
        accept(q, {"cloud", header(malformed), a}, cfg.wait + 16 + j);
        CHECK(events.back().code == "bad_header" && !q.pending());
    }
}
