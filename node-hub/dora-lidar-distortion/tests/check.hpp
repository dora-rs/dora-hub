#pragma once
#include "dora_lidar_distortion/core.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr))                                                                               \
            throw std::runtime_error(#expr);                                                       \
    } while (false)
using namespace distortion;
constexpr Ns t0 = 1700000000123456789;
inline Cloud point(float x = 10, float y = 0, float z = 0, uint32_t intensity = 0x7fc00001) {
    Cloud c{1, 1, std::vector<uint8_t>(16)};
    float p[] = {x, y, z};
    std::memcpy(c.points.data(), p, 12);
    std::memcpy(c.points.data() + 12, &intensity, 4);
    return c;
}
inline void near(const Cloud &c, Vec v, size_t i = 0) {
    float p[3];
    std::memcpy(p, c.points.data() + 16 * i, 12);
    for (int j = 0; j < 3; ++j)
        CHECK(std::abs(p[j] - v[j]) < 2e-6);
}
template <class F> void fails(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    CHECK(caught);
}
