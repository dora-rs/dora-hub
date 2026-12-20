#include "check.hpp"
#include <iostream>

int main() {
    Config cfg{"laser", "imu"};
    cfg.samples = 2;
    std::vector<Result> out;
    auto sink = [&](Result r) { out.push_back(std::move(r)); };
    Queue q(cfg, sink);
    Key i{"gyro", "imu", t0, 0};
    for (int n = 0; n < 5; ++n) {
        i.stamp = t0 + n * ms;
        q.sample(i, {}, n);
    }
    std::cout << "five samples: retained=" << q.count() << " events=" << out.size() << std::endl;
    CHECK(q.count() == 2 && q.retained() == 64);
    CHECK(out.empty());

    CHECK(q.evictions() == 3);
    Key k{"lidar", "laser", t0 + 3 * ms, 1};
    q.push(k, point(), {}, 6);
    q.push(k, {}, Times{ms}, 7);
    CHECK(out.size() == 1 && out.back().code == "ok");
    CHECK(out.back().left == t0 + 3 * ms && out.back().right == t0 + 4 * ms);
    near(*out.back().cloud, {10, 0, 0});
    q.restart();
    CHECK(q.count() == 0 && q.retained() == 0 && q.evictions() == 3);
    cfg.bytes = 64;
    cfg.samples = 4096;
    Queue pressure(cfg, sink);
    out.clear();
    for (int n = 0; n < 5; ++n) {
        i.stamp = t0 + n * ms;
        pressure.sample(i, {}, n);
    }
    CHECK(pressure.evictions() == 3 && pressure.count() == 2 && pressure.retained() == 64 &&
          out.empty());
    i.stamp = t0;
    pressure.sample(i, {}, 5);
    CHECK(out.size() == 1 && out.back().code == "imu_capacity");
    CHECK(pressure.evictions() == 3 && pressure.count() == 2 && pressure.retained() == 64);
}
