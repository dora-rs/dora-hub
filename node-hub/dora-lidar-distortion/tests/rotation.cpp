#include "check.hpp"
#include <limits>
int main() {
    Config cfg;
    cfg.gap = 100 * ms;
    Cloud empty;
    CHECK(correct(empty, {}, {}, t0, cfg) == 0);
    for (double w : {0., 1.5707963267948966, -1.5707963267948966, 1e-12}) {
        Samples s{{t0, {0, 0, w}}, {t0 + 100 * ms, {0, 0, w}}};
        Times ts{100 * ms, 0, 57 * ms, 57 * ms};
        Cloud c{2, 2, {}};
        for (auto d : ts) {
            auto p = point(10 * cos(w * d * 1e-9), -10 * sin(w * d * 1e-9), 0,
                           d ? 0x7fc00001 : 0x80000000);
            c.points.insert(c.points.end(), p.points.begin(), p.points.end());
        }
        auto original = c;
        CHECK(correct(c, ts, s, t0, cfg) == 0);
        for (int i = 0; i < 4; ++i) {
            near(c, {10, 0, 0}, i);
            CHECK(!std::memcmp(c.points.data() + 16 * i + 12, original.points.data() + 16 * i + 12,
                               4));
        }
        CHECK(c.width == 2 && c.height == 2);
    }
    // Linear rate w(t)=2+10t on bracketing samples. IMU X maps to lidar Z.
    cfg.mounting = {0, -sqrt(0.5), 0, sqrt(0.5)};
    Samples linear{
        {t0 - 10 * ms, {1.9, 0, 0}}, {t0 + 40 * ms, {2.4, 0, 0}}, {t0 + 110 * ms, {3.1, 0, 0}}};
    auto c = point();
    correct(c, {100 * ms}, linear, t0, cfg);
    near(c, {10 * cos(0.25), 10 * sin(0.25), 0});
    c = point(10);
    auto other = point(10);
    c.width = 2;
    c.points.insert(c.points.end(), other.points.begin(), other.points.end());
    correct(c, {100 * ms, 75 * ms}, linear, t0, cfg);
    double angle = 2 * .075 + 5 * .075 * .075;
    near(c, {10 * cos(angle), 10 * sin(angle), 0}, 1);
    cfg.mounting = {0, 0, 0, 1};
    // Two triangular profiles. Rx(0.2) Ry(0.3) applied to (0,0,1).
    Samples s{{t0, {8, 0, 0}}, {t0 + 50 * ms, {}}, {t0 + 100 * ms, {0, 12, 0}}};
    c = point(0, 0, 1);
    correct(c, {100 * ms}, s, t0, cfg);
    near(c, {sin(.3), -sin(.2) * cos(.3), cos(.2) * cos(.3)});
    c = point(NAN, 1, 2);
    auto original = c.points;
    CHECK(correct(c, {0}, s, t0, cfg) == 1 && c.points == original);
    c.points.pop_back();
    fails([&] { correct(c, {0}, s, t0, cfg); });
    c = point(0, std::numeric_limits<float>::max(), -std::numeric_limits<float>::max());
    fails([&] { correct(c, {50 * ms}, s, t0, cfg); });
}
