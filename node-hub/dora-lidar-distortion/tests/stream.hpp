#pragma once
#include "check.hpp"
#include "events.hpp"
#include <algorithm>
#include <deque>
#include <utility>

struct Script {
    Ns tick = 0;
    std::deque<Event> events;
    void add(Kind kind, Ns delay = ms) {
        events.push_back({kind, (events.empty() ? tick : events.back().arrival) + delay, {}});
    }
    void input(Input in, Ns delay = ms) {
        add(Kind::Input, delay);
        events.back().input = std::move(in);
    }
    Stream stream() {
        return {[this](uint64_t wait) {
                    const auto until = tick + Ns(wait) * ms;
                    if (events.empty() || events.front().arrival > until) {
                        tick = until;
                        return Event{Kind::Timeout, tick, {}};
                    }
                    auto e = std::move(events.front());
                    events.pop_front();
                    tick = std::max(tick, e.arrival);
                    e.arrival = tick;
                    return e;
                },
                [this] { return tick; },
                [this](Ns d) { tick += d; },
                {}};
    }
};
inline Input time_input(const Key &k, Ns offset = 0, int version = 1) {
    arrow::Int64Builder b;
    CHECK(b.Append(offset).ok());
    auto m = header(k);
    m->set_int("point_time_version", version);
    return {"point_time", std::move(m), b.Finish().ValueOrDie()};
}
inline Input gyro(Ns t) {
    uint8_t data[48]{};
    return {"imu", header({"gyro", "imu", t, 0}), bytes(data, 48)};
}
struct Capture {
    std::vector<Json> diag;
    std::vector<Cloud> clouds;
    Output sink() {
        return [this](std::string port, const Array &a, Meta) {
            if (port == "cloud") {
                clouds.push_back(decode(*a, 67108864));
                return;
            }
            CHECK(port == "diag");
            auto data = static_cast<const arrow::UInt8Array &>(*a).raw_values();
            diag.push_back(Json::parse(data, data + a->length()));
        };
    }
};
