#include "check.hpp"
#include <iostream>

int main() {
    Config cfg{"laser", "imu"};
    Key k{"lidar", "laser", t0, 1};
    for (bool cloud_first : {true, false}) {
        std::vector<Result> out;
        Queue q(cfg, [&](Result r) { out.push_back(std::move(r)); });
        if (cloud_first)
            q.push(k, point(), {}, 1);
        else
            q.push(k, {}, Times{ms}, 1);
        auto bytes = q.retained();
        if (cloud_first)
            q.push(k, Cloud{1, 1, {0}}, {}, 2);
        else
            q.push(k, {}, Times{-1}, 2);
        CHECK(out.size() == 1);
        std::cout << out.back().code << " pending=" << q.pending() << std::endl;
        CHECK(out.back().code == "duplicate_input" && q.pending() == 1);
        CHECK(q.retained() == bytes && q.deadline(INT64_MAX) == 1 + cfg.wait);
        if (cloud_first)
            q.push(k, {}, Times{ms}, 3);
        else
            q.push(k, point(), {}, 3);
        q.push(k, point(42), {}, 4);
        q.push(k, {}, Times{-1}, 5);
        q.push(k, {}, Times{0}, 6);
        q.push(k, Cloud{2, 2, {}}, {}, 7);
        CHECK(out.size() == 5);
        for (const auto &r : out)
            CHECK(r.code == "duplicate_input");
        CHECK(q.retained() == k.source.size() + k.frame.size() + 16 + 24);
        q.sample({"gyro", "imu", t0, 1}, {}, 8);
        q.sample({"gyro", "imu", t0 + ms, 2}, {}, 9);
        CHECK(out.size() == 6 && out.back().code == "ok" && out.back().end == t0 + ms);
        CHECK(out.back().wait == 8 && out.back().imu_wait == 6);
        near(*out.back().cloud, {10, 0, 0});
        CHECK(q.pending() == 0 && q.retained() == 64);
    }

    std::vector<Result> out;
    Queue q(cfg, [&](Result r) { out.push_back(std::move(r)); });
    q.push(k, point(), {}, 10);
    auto cost = q.retained();
    auto bad = k;
    bad.seq = -1;
    q.push(bad, point(), {}, 11);
    CHECK(out.back().code == "bad_header" && q.retained() == cost);
    auto other = k;
    other.source = "other";
    q.push(other, Cloud{1, 1, {}}, {}, 12);
    CHECK(out.back().code == "bad_cloud" && q.retained() == cost);
    q.push(k, Cloud{1, 1, {}}, {}, 9 + cfg.wait);
    CHECK(out.back().code == "duplicate_input" && q.deadline(INT64_MAX) == 10 + cfg.wait);
    q.push(k, Cloud{1, 1, {}}, {}, 10 + cfg.wait);
    CHECK(out.size() == 5 && out[3].timeout && out[3].code == "missing_point_time");
    CHECK(out[4].code == "late_or_duplicate" && !q.retained() && !q.pending());
    ++k.seq;
    q.push(k, point(), {}, 11 + cfg.wait);
    q.push(k, {}, Times{-1}, 12 + cfg.wait);
    CHECK(out.back().code == "bad_point_time" && !q.pending());
    q.push(k, {}, Times{0}, 13 + cfg.wait);
    CHECK(out.back().code == "late_or_duplicate");
}
