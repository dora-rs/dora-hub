#pragma once
#include "events.hpp"
#include <cmath>
#include <stdexcept>

namespace example {
using namespace distortion;
constexpr double speed = 1.5707963267948966;
constexpr Ns epoch = 1700000000123456789;
constexpr int warmup = 10, measured = 100;
struct Scenario {
    std::string name;
    bool missing, bench;
    int n, total;
    explicit Scenario(std::string mode)
        : name(mode), missing(mode == "missing-time"), bench(mode == "benchmark"),
          n(bench ? 100000 : 4000), total(missing ? 2
                                          : bench ? warmup + measured
                                                  : 3) {
        if (!missing && !bench && name != "dataflow")
            throw std::invalid_argument("scenario");
    }
    double rate(int seq) const {
        return bench || missing || seq == 0 ? speed : seq == 1 ? -speed : 0.;
    }
};
inline void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
inline Ns start(int seq) { return epoch + seq * 200 * ms; }
struct Target {
    double x, y, z;
    Ns offset;
};
inline Target wall(int i, int n) {
    // Two perpendicular walls. Acquire alternate walls at each step.
    double u = double(i / 2) / (n / 2 - 1);
    return {i % 2 ? 5 + 10 * u : 15, i % 2 ? 15 : 5 + 10 * u, (i % 5) * 0.25,
            std::llround(100 * ms * u)};
}
void check(Stream stream, const Scenario &s);
} // namespace example
