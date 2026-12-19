#include "dora_lidar_distortion/core.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace distortion {
namespace {
constexpr size_t sample_bytes = sizeof(Ns) + sizeof(Vec);
}
void Queue::finish(Result r) {
    auto it = frames.find(r.key);
    if (it != frames.end()) {
        bytes -= it->second.size;
        frames.erase(it);
    }
    decided.insert(r.key);
    history.push_back(r.key);
    if (history.size() > 4096) {
        decided.erase(history.front());
        history.pop_front();
    }
    emit(std::move(r));
}
// Only a reliable frame key and an already accepted component of this
// exact port can turn an invalid payload into a harmless duplicate.
bool Queue::duplicate(const Key &k, Port port, const std::string &reason) {
    if (decided.count(k)) {
        emit({k, "late_or_duplicate", reason});
        return true;
    }
    auto it = frames.find(k);
    if (it == frames.end())
        return false;
    const auto &f = it->second;
    if ((port == Port::Cloud && f.cloud) || (port == Port::PointTime && f.times)) {
        emit({k, "duplicate_input", reason});
        return true;
    }
    return false;
}
void Queue::reject(Key k, Port port, std::string code, std::string reason, Ns arrival) {
    poll(arrival);
    if (port == Port::Imu || k.stamp <= 0 || k.seq < 0 || k.frame.empty() || k.source.empty())
        return emit({k, code, reason});
    if (!duplicate(k, port, code + " " + reason))
        finish({k, code, reason});
}
void Queue::push(Key k, std::optional<Cloud> c, std::optional<Times> t, Ns arrival) {
    poll(arrival);
    if (c.has_value() == t.has_value())
        throw std::logic_error("expected one payload");
    if (k.stamp <= 0 || k.seq < 0 || k.source.empty() || k.frame.empty())
        return emit({k, "bad_header", "invalid key"});
    if (duplicate(k, c ? Port::Cloud : Port::PointTime, "first wins"))
        return;
    if (k.frame != cfg.lidar)
        return finish({k, "wrong_frame", k.frame});
    if (c && (c->points.size() % 16 || uint64_t(c->width) * c->height != c->points.size() / 16))
        return finish({k, "bad_cloud", "width x height mismatch"});
    Ns end = k.stamp;
    if (t) {
        for (auto offset : *t) {
            try {
                check_offset(k.stamp, offset, cfg.scan);
            } catch (const std::invalid_argument &e) {
                return finish({k, "bad_point_time", e.what()});
            }
            end = std::max(end, k.stamp + offset);
        }
    }
    auto it = frames.find(k);
    bool fresh = it == frames.end();
    if (fresh && frames.size() >= cfg.frames)
        return finish({k, "queue_frames"});
    size_t cost = c ? c->points.size() : t->size() * sizeof(Ns);
    if (fresh)
        cost += k.source.size() + k.frame.size() + 2 * sizeof(Ns);
    if (cost > cfg.bytes - bytes)
        return finish({k, "queue_bytes"});
    auto &f = frames[k];
    if (fresh)
        f.first = arrival;
    bytes += cost;
    f.size += cost;
    if (c)
        f.cloud = std::move(c);
    else {
        f.times = std::move(t);
        f.end = end;
    }
    if (f.cloud && f.times)
        f.paired = arrival;
    if (f.cloud && f.times && f.times->size() != f.cloud->points.size() / 16)
        return finish({k, "bad_point_time", "length mismatch"});
    examine(arrival, false);
}
void Queue::sample(Key k, Vec w, Ns arrival) {
    poll(arrival);
    if (k.stamp <= 0 || k.seq < 0 || k.source.empty())
        return emit({k, "bad_header", "invalid IMU key"});
    if (k.frame != cfg.imu || (!source.empty() && source != k.source))
        return emit({k, "imu_source_mismatch"});
    for (double x : w)
        if (!std::isfinite(x))
            return emit({k, "bad_imu", "nonfinite gyro"});
    auto it = samples.find(k.stamp);
    if (it != samples.end())
        return emit({k, it->second == w ? "duplicate_imu" : "imu_conflict", "first wins"});
    if (samples.size() >= cfg.samples || cfg.bytes - bytes < sample_bytes) {
        if (samples.empty() || samples.begin()->first > k.stamp)
            return emit({k, "imu_capacity"});
        samples.erase(samples.begin());
        bytes -= sample_bytes;
        ++evicted;
    }
    source = k.source;
    samples.emplace(k.stamp, w);
    bytes += sample_bytes;
    examine(arrival, false);
}
Ns Queue::deadline(Ns next) const {
    for (const auto &item : frames)
        next = std::min(next, item.second.first + cfg.wait);
    return next;
}
void Queue::poll(Ns tick, bool drain) {
    if (drain || deadline(INT64_MAX) <= tick)
        examine(tick, drain);
}
void Queue::examine(Ns tick, bool drain) {
    for (auto it = frames.begin(); it != frames.end();) {
        auto &[k, f] = *it++;
        Result r{k};
        r.end = f.end;
        r.wait = tick - f.first;
        if (f.cloud && f.times)
            r.imu_wait = tick - f.paired;
        if (!f.cloud)
            r.code = "orphan_point_time";
        else if (!f.times)
            r.code = "missing_point_time";
        else if (!f.times->empty())
            r.code = coverage(samples, k.stamp, f.end, cfg.gap, r.left, r.right);
        if (!r.code.empty()) {
            r.timeout = r.wait >= cfg.wait;
            if (!drain && !r.timeout)
                continue;
        } else {
            auto start = now();
            try {
                r.invalid = correct(*f.cloud, *f.times, samples, k.stamp, cfg);
                r.cloud = std::move(f.cloud);
                r.code = "ok";
            } catch (const std::overflow_error &e) {
                r.code = "numeric_overflow";
                r.reason = e.what();
            } catch (const std::invalid_argument &e) {
                r.code = "invalid_motion";
                r.reason = e.what();
            }
            r.core = now() - start;
        }
        finish(std::move(r));
    }
}
void Queue::restart() {
    while (!frames.empty())
        finish({frames.begin()->first, "session_reset"});
    samples.clear();
    source.clear();
    bytes = 0;
    history.clear();
    decided.clear();
}
} // namespace distortion
