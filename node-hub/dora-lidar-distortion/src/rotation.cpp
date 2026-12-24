#include "dora_lidar_distortion/core.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace distortion {
Ns now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
void check_offset(Ns stamp, Ns offset, Ns limit) {
    if (stamp <= 0 || offset < 0 || offset > limit || stamp > INT64_MAX - offset)
        throw std::invalid_argument("negative, out of range or overflowing timestamp");
}
std::string coverage(const Samples &s, Ns start, Ns end, Ns gap, Ns &left, Ns &right) {
    auto a = s.upper_bound(start), b = s.lower_bound(end);
    left = a == s.begin() ? 0 : std::prev(a)->first;
    right = b == s.end() ? 0 : b->first;
    if (!left || !right)
        return "imu_not_covered";
    for (auto it = std::prev(a); it != b; ++it)
        if (std::next(it)->first - it->first > gap)
            return "imu_gap";
    return {};
}
namespace {
Vec rotate(const Quat &q, const Vec &v) {
    Vec t{}, r{};
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3, k = (i + 2) % 3;
        t[i] = 2 * (q[j] * v[k] - q[k] * v[j]);
    }
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3, k = (i + 2) % 3;
        r[i] = v[i] + q[3] * t[i] + q[j] * t[k] - q[k] * t[j];
    }
    return r;
}
Vec blend(const Vec &a, const Vec &b, double u) {
    Vec w{};
    for (int i = 0; i < 3; ++i)
        w[i] = (1 - u) * a[i] + u * b[i];
    return w;
}
struct Knot {
    Ns t;
    Vec w;
    Quat q;
};
// Integrate the body-frame rate over a full or partial linear segment.
Quat advance(const Knot &a, const Vec &b, Ns t) {
    double dt = (t - a.t) * 1e-9;
    Vec h = blend(a.w, b, 0.5);
    for (auto &x : h)
        x *= 0.5 * dt;
    double angle = std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
    if (!std::isfinite(angle))
        throw std::overflow_error("rotation overflow");
    if (angle == 0)
        return a.q;
    double scale = angle < 1e-8 ? 1 - angle * angle / 6 : std::sin(angle) / angle;
    for (auto &x : h)
        x *= scale;
    const auto &q = a.q;
    double c = std::cos(angle);
    Quat r{0, 0, 0, q[3] * c};
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3, k = (i + 2) % 3;
        r[i] = q[3] * h[i] + c * q[i] + q[j] * h[k] - q[k] * h[j];
        r[3] -= q[i] * h[i];
    }
    double norm = 0;
    for (double x : r)
        norm += x * x;
    norm = std::sqrt(norm);
    for (double &x : r)
        x /= norm;
    return r;
}
template <class T> T little(T value) {
    uint16_t one = 1;
    if (*reinterpret_cast<unsigned char *>(&one) == 0) {
        auto p = reinterpret_cast<unsigned char *>(&value);
        std::reverse(p, p + sizeof(T));
    }
    return value;
}
} // namespace
size_t correct(Cloud &cloud, const Times &times, const Samples &s, Ns t0, const Config &cfg) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (uint64_t(cloud.width) * cloud.height != times.size() || cloud.points.size() % 16 ||
        cloud.points.size() / 16 != times.size())
        throw std::invalid_argument("point count mismatch");
    if (times.empty())
        return 0;
    Ns end = t0, left, right;
    for (auto d : times) {
        check_offset(t0, d, cfg.scan);
        end = std::max(end, t0 + d);
    }
    auto status = coverage(s, t0, end, cfg.gap, left, right);
    if (!status.empty())
        throw std::invalid_argument(status);
    std::vector<Knot> path;
    auto append = [&](Ns t, Vec rate) {
        auto w = rotate(cfg.mounting, rate);
        for (double x : w)
            if (!std::isfinite(x))
                throw std::invalid_argument("nonfinite gyro");
        auto q = path.empty() ? Quat{0, 0, 0, 1} : advance(path.back(), w, t);
        path.push_back({t, w, q});
    };
    auto boundary = [&](Ns t) {
        auto b = s.lower_bound(t);
        if (b->first == t)
            return b->second;
        auto a = std::prev(b);
        return blend(a->second, b->second, double(t - a->first) / (b->first - a->first));
    };
    append(t0, boundary(t0));
    for (auto it = s.upper_bound(t0); it != s.end() && it->first < end; ++it)
        append(it->first, it->second);
    if (end != t0)
        append(end, boundary(end));
    size_t invalid = 0;
    for (size_t i = 0; i < times.size(); ++i) {
        auto p = cloud.points.data() + 16 * i;
        Vec v{};
        for (int k = 0; k < 3; ++k) {
            float x;
            std::memcpy(&x, p + 4 * k, 4);
            v[k] = little(x);
        }
        if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) {
            ++invalid;
            continue;
        }
        Ns t = t0 + times[i];
        auto b = std::lower_bound(path.begin(), path.end(), t,
                                  [](const Knot &k, Ns time) { return k.t < time; });
        Quat q = b->q;
        if (b->t != t) {
            auto &a = *std::prev(b);
            q = advance(a, blend(a.w, b->w, double(t - a.t) / (b->t - a.t)), t);
        }
        auto r = rotate(q, v);
        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(r[k]) || std::abs(r[k]) > std::numeric_limits<float>::max())
                throw std::overflow_error("XYZ float32 overflow");
            float x = little(static_cast<float>(r[k]));
            std::memcpy(p + 4 * k, &x, 4);
        }
    }
    return invalid;
}
} // namespace distortion
