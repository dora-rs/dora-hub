#include "dora_time_align/aligner.hpp"
#include "delivery.hpp"
#include "event_loop.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace dora_time_align;

constexpr Port ref = Port::cloud;
constexpr Port aux = Port::image;

Config config() {
    Config c;
    c.enabled = {true, true, false};
    c.window_ns = 5;
    c.max_age_ns = 1000;
    c.max_wait_ns = 10;
    return c;
}

Input message(Port port, std::int64_t time, std::int64_t seq = 1, std::uint64_t bytes = 1) {
    return {port, {Header{time, name(port), name(port), seq, Validity::ok, {}, {}}, {}, bytes},
            Rejection::none, {}};
}

const Group& one(const std::vector<Group>& result) {
    CHECK(result.size() == 1);
    return result.front();
}

const Member& at(const Group& group, Port port) {
    return group.members[index(port)].value();
}

void nearest_and_age() {
    for (const auto dt : {-6, -5, 0, 5, 6}) {
        for (const auto extra : {0, 1}) {
            Aligner aligner(config());
            aligner.push(message(aux, 100 + dt), {200, 0});
            CHECK(aligner.push(message(ref, 100), {200, 1}).empty());
            const auto groups = aligner.tick({1100 + std::max(0, dt) + extra, 11});
            const auto& group = one(groups);
            const bool matched = dt >= -5 && dt <= 5;
            const bool stale = dt != 0 || extra;
            CHECK(at(group, aux).input.has_value() == matched);
            CHECK(group.validity == (!matched ? Validity::unpaired : stale ? Validity::stale : Validity::ok));
            if (matched) CHECK(at(group, aux).dt_ns == dt);
        }
    }
    auto c = config();
    c.window_ns = 0;
    c.max_age_ns = 0;
    c.max_wait_ns = 0;
    Aligner exact(c);
    exact.push(message(aux, 100), {100, 0});
    CHECK(one(exact.push(message(ref, 100), {100, 0})).validity == Validity::ok);

    Aligner order(config());
    order.push(message(aux, 105), {200, 0});
    order.push(message(aux, 95, 5), {200, 1});
    order.push(message(ref, 100), {200, 2});
    auto first_tie = message(aux, 95, 4);
    first_tie.sample.header.source = "selected";
    order.push(std::move(first_tie), {200, 3});
    order.push(message(aux, 95, 4), {200, 4});
    const auto ordered = order.tick({200, 12});
    CHECK(at(one(ordered), aux).input->header.source == "selected");
    CHECK(at(one(ordered), aux).input->header.seq == 4);
    CHECK(at(one(ordered), aux).dt_ns == -5);
}

void overlap() {
    for (const bool unique : {true, false}) {
        auto c = config();
        c.unique = unique;
        Aligner aligner(c);
        aligner.push(message(aux, 100, 7), {200, 0});
        aligner.push(message(ref, 100, 1), {200, 1});
        aligner.push(message(ref, 102, 2), {200, 2});
        const auto groups = aligner.push(message(aux, 102, 8), {200, 12});
        CHECK(groups.size() == 2 && groups[0].set_seq == 1 && groups[1].set_seq == 2);
        CHECK(at(groups[0], aux).input->header.seq == 7);
        CHECK(groups[1].validity == (unique ? Validity::unpaired : Validity::ok));
        if (!unique) {
            CHECK(at(groups[1], aux).input->header.seq == 7);
            CHECK(at(groups[1], aux).dt_ns == -2);
            CHECK(at(groups[0], aux).dt_ns == 0);
        }
        CHECK(aligner.finish({200, 12}).empty());
    }
}

void recovery() {
    auto c = config();
    c.max_wait_ns = 0;
    Aligner aligner(c);
    CHECK(one(aligner.push(message(ref, 100), {200, 0})).validity == Validity::missing);
    auto bad = message(aux, 100);
    bad.rejection = Rejection::bad_payload;
    aligner.push(std::move(bad), {200, 1});
    auto groups = aligner.push(message(ref, 100), {200, 2});
    CHECK(at(one(groups), aux).header.reason.find("bad_payload") != std::string::npos);
    aligner.push(message(aux, 100), {200, 3});
    groups = aligner.push(message(ref, 100), {200, 4});
    CHECK(one(groups).validity == Validity::ok && at(one(groups), aux).header.reason.empty());
    CHECK(one(aligner.push(message(ref, 100), {200, 5})).validity == Validity::unpaired);
    aligner.push(message(aux, 100), {200, 6});
    CHECK(one(aligner.push(message(ref, 100), {200, 7})).validity == Validity::ok);
    aligner.push(message(aux, 202), {200, 8});
    CHECK(aligner.take_stats().streams[index(aux)].future_stamp == 1);
    aligner.push(message(aux, 101), {200, 9});
    groups = aligner.push(message(ref, 98), {100, 10});
    CHECK(one(groups).validity == Validity::rejected);
    CHECK(at(one(groups), aux).header.reason.find("clock_rollback") != std::string::npos);
}

void pressure_and_delivery() {
    auto c = config();
    c.queue = 1;
    c.queue_bytes = 4;
    Aligner aligner(c);
    aligner.push(message(aux, 100, 1, 1), {200, 0});
    aligner.push(message(ref, 100, 1, 3), {200, 1});
    CHECK(aligner.cached_bytes() == 4);
    const auto pressure = aligner.push(message(ref, 100, 2, 2), {200, 2});
    CHECK(one(pressure).set_seq == 1 && at(one(pressure), aux).input.has_value());
    const auto oversize = aligner.push(message(ref, 100, 3, 5), {200, 3});
    CHECK(oversize.size() == 2 && oversize[0].set_seq == 2 && oversize[1].set_seq == 3);
    CHECK(aligner.pending() == 0 && aligner.cached_bytes() == 0);
    aligner.push(message(aux, 100, 1, 5), {200, 4});
    CHECK(aligner.cached_bytes() == 0 && aligner.pending() == 0);
    for (std::int64_t t = 5; t < 100; ++t) {
        aligner.push(message(aux, 100 + t, t, 4), {200, t});
        CHECK(aligner.cached_bytes() == 4 && aligner.cached(aux) == 1);
    }
    const auto stats = aligner.take_stats();
    CHECK(stats.valid_references == 3 && stats.decided == 3);
    CHECK(stats.streams[index(aux)].evicted == 94);
    CHECK(stats.streams[index(aux)].over_budget == 1);
    CHECK(stats.streams[index(ref)].over_budget == 1);

    Delivery delivery;
    std::set<Port> calls;
    const auto send = [&](const Group&, Port port, const Member&) {
        CHECK(calls.insert(port).second);
        if (port == aux) throw std::runtime_error("模拟发送失败");
    };
    const auto report = [](auto seq, const auto& success, const auto& failed) {
        CHECK(seq == 2 && success.size() == 1 && failed.size() == 1);
    };
    CHECK(!deliver(oversize, delivery, send, report));
    CHECK(aligner.finish({200, 100}).empty());
    CHECK(delivery.complete == 0 && delivery.partial_failure == 1 && delivery.cancelled == 1);
    CHECK(calls.size() == 2);

    Delivery all_failed;
    std::size_t attempts = 0;
    const auto fail_every_port = [&](const Group&, Port, const Member&) {
        ++attempts;
        throw std::runtime_error("模拟全部发送失败");
    };
    const auto report_all = [](auto seq, const auto& success, const auto& failed) {
        CHECK(seq == 2 && success.empty() && failed.size() == 2);
    };
    CHECK(!deliver(oversize, all_failed, fail_every_port, report_all));
    CHECK(attempts == 2 && all_failed.complete == 0 && all_failed.partial_failure == 0);
    CHECK(all_failed.total_failure == 1 && all_failed.cancelled == 1);
}

void pressure_incoming() {
    const auto t = 100 * ns_per_ms;
    for (const bool byte_limit : {false, true}) {
        for (const bool unique : {false, true}) {
            for (const bool at_deadline : {false, true}) {
                auto c = config();
                c.queue = byte_limit ? 4 : 1;
                c.queue_bytes = byte_limit ? 8 : 100;
                c.window_ns = 20 * ns_per_ms;
                c.max_age_ns = 100 * ns_per_ms;
                c.unique = unique;
                Aligner aligner(c);
                aligner.push(message(aux, t - c.window_ns, 10, 4), {t, 0});
                aligner.push(message(ref, t, 40, 4), {t, 1});
                const auto groups = aligner.push(message(aux, t, 11, 5),
                                                 {t, at_deadline ? 11 : 10});
                CHECK(at(one(groups), ref).input->header.seq == 40);
                CHECK(at(one(groups), aux).input->header.seq == (at_deadline ? 10 : 11));
                CHECK(aligner.cached_bytes() <= c.queue_bytes && aligner.cached(aux) <= c.queue);
                CHECK(aligner.take_stats().pressure_decisions == (at_deadline ? 0 : 1));
                aligner.push(message(ref, t, 41), {t, 12});
                const auto following = aligner.finish({t, 13});
                if (unique && !at_deadline) {
                    CHECK(at(one(following), aux).input->header.seq == 10);
                } else {
                    CHECK(at(one(following), aux).input->header.seq == 11);
                }
            }
        }
    }

    auto c = config();
    c.queue = 1;
    Aligner more(c);
    auto invalid = message(aux, 80);
    invalid.rejection = Rejection::bad_payload;
    more.push(message(aux, 80), {200, 0});
    more.push(std::move(invalid), {200, 1});
    more.push(message(ref, 100), {200, 2});
    const auto groups = more.push(message(aux, 120), {200, 3});
    CHECK(at(one(groups), aux).header.reason.find("bad_payload") != std::string::npos);
    more.push(message(ref, 120), {200, 4});
    CHECK(one(more.finish({200, 5})).validity == Validity::ok);
}

void upstream_sessions() {
    Aligner aligner(config());
    const Mask image{false, true, false};
    aligner.push(message(aux, 100, 20), {110, 0});
    aligner.push(message(ref, 100, 50), {110, 1});
    const auto old = aligner.upstream_failed(image, {110, 2});
    CHECK(at(one(old), aux).input->header.seq == 20);
    CHECK(aligner.cached(aux) == 0);
    aligner.push(message(aux, 104, 21), {112, 3});
    aligner.push(message(ref, 104, 51), {112, 4});
    const auto outage = aligner.reset(image, {114, 5});
    CHECK(!at(one(outage), aux).input);
    CHECK(at(one(outage), aux).header.reason.find("upstream_failed") != std::string::npos);
    aligner.push(message(aux, 114, 22), {118, 6});
    aligner.push(message(ref, 118, 52), {118, 7});
    aligner.push(message(aux, 117, 23), {118, 8});
    const auto recovered = aligner.finish({118, 9});
    CHECK(one(recovered).validity == Validity::ok);
    CHECK(at(one(recovered), aux).input->header.seq == 23);
    CHECK(aligner.take_stats().streams[index(aux)].outside_session == 2);

    Aligner ref_restart(config());
    ref_restart.push(message(aux, 110), {110, 0});
    ref_restart.reset({true, false, false}, {111, 1});
    CHECK(ref_restart.cached(aux) == 0);
    ref_restart.push(message(ref, 111), {112, 2});
    CHECK(ref_restart.pending() == 0);
    CHECK(ref_restart.take_stats().bad_references == 1);
}

void simultaneous_degradation() {
    auto c = config();
    c.enabled = {true, true, true};
    c.max_age_ns = 20;
    Aligner aligner(c);
    aligner.push(message(aux, 95), {105, 0});
    auto imu = message(Port::imu, 101);
    imu.sample.header.validity = Validity::rejected;
    imu.sample.header.reason = "calibration";
    aligner.push(std::move(imu), {105, 1});
    aligner.push(message(ref, 100), {105, 2});
    const auto degraded = aligner.tick({120, 12});
    CHECK(one(degraded).validity == Validity::stale);
    for (const auto port : ports) {
        const auto& reason = at(one(degraded), port).header.reason;
        CHECK(reason.find("image=age_exceeded") != std::string::npos);
        CHECK(reason.find("imu=rejected (calibration)") != std::string::npos);
    }
    aligner.push(message(aux, 121), {122, 13});
    aligner.push(message(Port::imu, 121), {122, 14});
    aligner.push(message(ref, 121), {122, 15});
    const auto recovered = aligner.finish({123, 16});
    CHECK(one(recovered).validity == Validity::ok);
    CHECK(at(one(recovered), ref).header.reason.empty());
}

void tail_inputs() {
    Aligner aligner(config());
    const std::array events{LoopEvent::stop, LoopEvent::other, LoopEvent::other, LoopEvent::closed};
    const std::array<std::int64_t, 2> ref_ids{101, 205};
    std::size_t read{};
    Clocks now{200, 0};
    const auto receive = [&](auto timeout) {
        CHECK(read < events.size() && timeout > 0);
        const auto kind = events[read++];
        now.steady_ns += 1;
        return std::pair{kind, kind == LoopEvent::other ? ref_ids.at(read - 2) : 0};
    };
    const auto process = [&](auto id, Clocks time, bool draining) {
        CHECK(draining);
        CHECK(aligner.push(message(ref, 100, id), time).empty());
    };
    const auto end = read_events(receive, process, [&] { return now; }, [] { return ns_per_ms; });
    CHECK(end == LoopExit::closed && read == events.size());
    const auto groups = aligner.finish(now);
    CHECK(groups.size() == ref_ids.size());
    std::vector<std::int64_t> delivered;
    Delivery delivery;
    auto send = [&](const Group&, Port port, const Member& member) {
        if (port == ref) delivered.push_back(member.input->header.seq);
    };
    CHECK(deliver(groups, delivery, send, [](auto&&...) {}));
    CHECK(std::equal(delivered.begin(), delivered.end(), ref_ids.begin(), ref_ids.end()));
    CHECK(delivery.complete == 2 && aligner.finish(now).empty());

    Aligner bounded(config());
    bounded.push(message(ref, 100, 505), {200, 0});
    now.steady_ns = 0;
    read = 0;
    const auto no_close = [&](auto wait_ms) {
        if (read++ == 0) return std::pair{LoopEvent::stop, 0};
        now.steady_ns += wait_ms * ns_per_ms;
        // 重复 Stop 不延长等待。
        return std::pair{LoopEvent::stop, 0};
    };
    CHECK(read_events(no_close, process, [&] { return now; }, [] { return ns_per_ms; }) ==
          LoopExit::drain_timeout);
    CHECK(read == 2 && bounded.cancel() == 1 && bounded.cancel() == 0);
}

void configuration_deadlines() {
    const auto last = std::numeric_limits<std::int64_t>::max();
    for (const auto* key : {"MAX_WAIT_MS", "DIAG_EVERY_MS"}) {
        CHECK(deadline_after(last - 5, 5, key) == last);
        try {
            deadline_after(last - 5, 6, key);
            CHECK(false);
        } catch (const std::overflow_error& error) {
            CHECK(std::string(error.what()).find(key) != std::string::npos);
        }
    }
}

}  // namespace

int main() {
    nearest_and_age();
    overlap();
    recovery();
    pressure_and_delivery();
    pressure_incoming();
    upstream_sessions();
    simultaneous_degradation();
    tail_inputs();
    configuration_deadlines();
    {
        Aligner stopped(config());
        stopped.push(message(ref, 100), {200, 0});
        CHECK(stopped.cancel() == 1);
        CHECK(stopped.cancel() == 0 && stopped.finish({200, 1}).empty());
    }
    auto c = config();
    c.window_ns = std::numeric_limits<std::int64_t>::max();
    Aligner limits(c);
    limits.push(message(ref, 1), {std::numeric_limits<std::int64_t>::max(), 0});
    limits.push(message(aux, std::numeric_limits<std::int64_t>::max()), {std::numeric_limits<std::int64_t>::max(), 1});
    const auto groups = limits.tick({std::numeric_limits<std::int64_t>::max(), 10});
    CHECK(at(one(groups), aux).dt_ns == std::numeric_limits<std::int64_t>::max() - 1);
}
