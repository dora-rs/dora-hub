#include "check.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
int main() {
    Config cfg;
    cfg.lidar = "laser";
    cfg.imu = "imu";
    std::vector<Result> out;
    auto record = [&](Result r) { out.push_back(std::move(r)); };
    Queue q(cfg, record);
    Key k{"lidar", "laser", t0, 1}, i{"gyro", "imu", t0, 2};
    auto sample = [&](Ns d, Vec v = Vec{}) {
        i.stamp = t0 + d;
        q.sample(i, v, 0);
    };
    auto send = [&](Ns d) {
        q.push(k, {}, Times{d}, 0);
        q.push(k, point(), {}, 0);
    };
    auto last = [&](std::string code) { CHECK(!out.empty() && out.back().code == code); };
    send(20 * ms);
    sample(0);
    sample(20 * ms + 1);
    CHECK(out.empty());
    sample(10 * ms);
    last("ok");
    near(*out.back().cloud, {10, 0, 0});
    CHECK(out.back().left == t0 && out.back().right == t0 + 20 * ms + 1);
    send(20 * ms);
    last("late_or_duplicate");
    sample(0);
    last("duplicate_imu");
    sample(0, {0, 1, 0});
    last("imu_conflict");
    i.source = "other";
    sample(0);
    last("imu_source_mismatch");
    i.source = "gyro";
    sample(1, {NAN, 0, 0});
    last("bad_imu");
    q.restart();
    send(20 * ms);
    sample(0);
    sample(20 * ms + 1);
    q.poll(cfg.wait);
    last("imu_gap");
    CHECK(out.back().timeout);
    q.restart();
    send(20 * ms);
    sample(20 * ms);
    q.poll(cfg.wait);
    last("imu_not_covered");
    q.restart();
    send(20 * ms);
    sample(0);
    q.poll(0, true);
    last("imu_not_covered");
    q.restart();
    send(20 * ms);
    sample(20 * ms);
    sample(0);
    last("ok");
    q.restart();
    auto other = k;
    other.seq++;
    q.push(k, point(), {}, 10);
    q.push(other, {}, Times{0}, 11);
    CHECK(q.deadline(INT64_MAX) == 10 + cfg.wait);
    q.poll(9 + cfg.wait);
    CHECK(q.pending() == 2);
    q.poll(10 + cfg.wait);
    last("missing_point_time");
    CHECK(out.back().key.seq == 1);
    q.poll(11 + cfg.wait);
    last("orphan_point_time");
    CHECK(q.retained() == 0);
    q.push(k, {}, Times{0}, cfg.wait + 20);
    last("late_or_duplicate");
    q.restart();
    q.push(k, point(), {}, 0);
    q.restart();
    last("session_reset");
    q.push(k, {}, Times{}, 0);
    CHECK(q.pending() == 1);
    q.push(k, Cloud{0, 1, {}}, {}, 0);
    last("ok");
    CHECK(out.back().cloud->height == 1);
    for (Ns d : std::array<Ns, 3>{Ns{-1}, cfg.scan + Ns{1}, INT64_MAX}) {
        ++k.seq;
        q.push(k, {}, Times{d}, 0);
        last("bad_point_time");
    }
    ++k.seq;
    k.stamp = INT64_MAX;
    q.push(k, {}, Times{1}, 0);
    last("bad_point_time");
    k.stamp = t0;
    q.push(k, point(), {}, 0);
    q.push(k, point(), {}, 1);
    last("duplicate_input");
    q.push(k, {}, Times{}, 2);
    last("bad_point_time");
    cfg.frames = 1;
    cfg.samples = 2;
    Queue limited(cfg, record);
    limited.push(k, point(), {}, 0);
    limited.push(other, point(), {}, 1);
    last("queue_frames");
    const auto before_roll = out.size();
    for (int n = 0; n < 5; ++n) {
        i.stamp = t0 + n;
        limited.sample(i, {}, n);
    }
    CHECK(out.size() == before_roll && limited.evictions() == 3);
    CHECK(limited.count() == 2);
    cfg.bytes = 8;
    Queue tiny(cfg, record);
    tiny.push(k, point(), {}, 0);
    last("queue_bytes");
    CHECK(tiny.pending() == 0 && tiny.retained() == 0);
    // Non-monotonic times must use the maximum, including an interior point.
    Queue replay(Config{"laser", "imu"}, record);
    auto pair = point();
    pair.width = 2;
    auto second = point();
    pair.points.insert(pair.points.end(), second.points.begin(), second.points.end());
    replay.push(k, {}, Times{20 * ms, 0}, 1);
    replay.push(k, pair, {}, 2);
    i.stamp = t0;
    replay.sample(i, {}, 3);
    CHECK(replay.pending() == 1);
    i.stamp = t0 + 20 * ms;
    replay.sample(i, {}, 8);
    last("ok");
    CHECK(out.back().end == t0 + 20 * ms && out.back().wait == 7 && out.back().imu_wait == 6);
    CHECK(replay.retained() == 64);
    ++k.seq;
    k.stamp = t0 + 20 * ms;
    replay.push(k, point(), {}, 9);
    replay.push(k, {}, Times{0}, 10);
    last("ok");
    CHECK(out.back().left == k.stamp);
    replay.restart();
    replay.push(k, point(), {}, 11);
    replay.push(k, {}, Times{0}, 12);
    replay.poll(13, true);
    last("imu_not_covered");
    ++k.seq;
    replay.push(k, point(), {}, 14);
    replay.poll(15, true);
    last("missing_point_time");
    CHECK(!out.back().timeout);
    for (int j = 0; j < 4100; ++j) {
        ++k.seq;
        replay.push(k, {}, Times{-1}, 16);
    }
    replay.push(k, Cloud{}, {}, 17);
    last("late_or_duplicate");
    k.seq -= 4099;
    replay.push(k, Cloud{}, {}, 18);
    replay.push(k, {}, Times{}, 19);
    last("ok");
    Queue broken(cfg, [](Result) { throw std::runtime_error("send failed"); });
    fails([&] { broken.push(k, point(), {}, 0); });
}
