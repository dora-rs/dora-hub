#include "stream.hpp"
#include <iostream>

int main() {
    Script s;
    for (int n = 0; n < 5000; ++n)
        s.input(gyro(t0 + n * 5 * ms), 1000);
    s.add(Kind::AllInputsClosed, 25 * ms);
    Config cfg{"laser", "imu"};
    cfg.period = 12 * ms;
    Capture out;
    run_node(s.stream(), cfg, out.sink());
    std::cout << "diagnostics=" << out.diag.size() << std::endl;
    CHECK(out.diag.size() == 3);
    for (int n = 0; n < 3; ++n) {
        auto &j = out.diag[n];
        CHECK(j.at("code") == (n < 2 ? "periodic" : "summary"));
        CHECK(j.at("counts").at("imu_evicted") == 904);
        CHECK(j.at("rejected") == 0 && j.at("timeouts") == 0 && j.at("samples") == 4096);
    }

    // Keep the latest interpolation interval usable and retain lifetime
    // counts when all sensor data is flushed on restart.
    Script more;
    for (int n = 0; n < 5000; ++n)
        more.input(gyro(t0 + n * 5 * ms), 1000);
    Key k{"lidar", "laser", t0 + 4998 * 5 * ms, 1};
    more.input({"cloud", header(k), encode(point())});
    more.input(time_input(k, 5 * ms));
    more.add(Kind::NodeRestarted);
    more.add(Kind::AllInputsClosed);
    Capture replay;
    run_node(more.stream(), cfg, replay.sink());
    CHECK(replay.clouds.size() == 1 && replay.diag.size() == 2);
    near(replay.clouds[0], {10, 0, 0});
    CHECK(replay.diag[0].at("imu_right_ns") == k.stamp + 5 * ms);
    CHECK(replay.diag[1].at("samples") == 0 &&
          replay.diag[1].at("counts").at("imu_evicted") == 904);
}
