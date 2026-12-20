#include "diagnostics.hpp"
#include "test_support.hpp"

namespace {

using namespace dora_time_align;
using Json = nlohmann::json;
constexpr auto ms = ns_per_ms;

Input sample(Port port, std::int64_t stamp) {
    return {port, {Header{stamp, name(port), name(port), 1, Validity::ok, {}, {}}, {}, 1},
            Rejection::none, {}};
}

Json offsets(std::uint64_t count, Json min, Json max, std::array<std::uint64_t, 5> bins) {
    return {{"count", count}, {"min", min}, {"max", max}, {"bins", bins}};
}

Json group_counts(int paired, int unpaired, int stale, int missing) {
    return {{"paired", paired}, {"unpaired", unpaired}, {"stale", stale}, {"missing", missing},
            {"low_confidence", 0}, {"rejected", 0}};
}

Json complete_delivery(int complete) {
    return {{"complete", complete}, {"partial_failure", 0}, {"total_failure", 0}, {"cancelled", 0}};
}

void check_totals(const Json& snapshot, int interval, int total) {
    CHECK(snapshot.at("valid_references") == interval && snapshot.at("decided") == interval);
    CHECK(snapshot.at("delivery") == complete_delivery(interval));
    const auto& totals = snapshot.at("totals");
    CHECK(totals.at("valid_references") == total && totals.at("decided") == total);
    CHECK(totals.at("delivery") == complete_delivery(total));
}

void periodic_diagnostics() {
    Config config;
    config.enabled = {true, true, true};
    config.window_ns = 2 * ms;
    config.max_wait_ns = 3 * ms;
    config.max_age_ns = 12 * ms;
    config.diag_every_ns = 75 * ms;
    config.queue = 8;
    config.queue_bytes = 4096;

    constexpr auto start = 5 * ms;
    Clocks now{1000 * ms, start};
    Aligner aligner(config);
    Diagnostics diagnostics(config, now.steady_ns);
    Delivery delivery;
    int emitted_members = 0;
    const auto advance = [&](std::int64_t deadline) {
        CHECK(deadline >= now.steady_ns);
        now.unix_ns += deadline - now.steady_ns;
        now.steady_ns = deadline;
    };
    const auto decide = [&](std::int64_t stamp, Validity validity) {
        CHECK(aligner.push(sample(Port::cloud, stamp), now).empty());
        const auto deadline = now.steady_ns + 3 * ms;
        CHECK(aligner.next_deadline() == deadline);
        advance(deadline);
        const auto groups = aligner.tick(now);
        CHECK(groups.size() == 1 && groups.front().validity == validity);
        const auto send = [&](const Group&, Port, const Member&) { ++emitted_members; };
        CHECK(deliver(groups, delivery, send, [](auto&&...) {}));
    };
    const auto match = [&](std::int64_t stamp, std::int64_t image_dt, std::int64_t imu_dt, Validity validity) {
        CHECK(aligner.push(sample(Port::image, stamp + image_dt), now).empty());
        CHECK(aligner.push(sample(Port::imu, stamp + imu_dt), now).empty());
        decide(stamp, validity);
    };

    decide(now.unix_ns - 3 * ms, Validity::missing);
    constexpr std::array<std::int64_t, 9> image{-ms - 1, -ms, -ms + 1, -1, 0, 1, ms - 1, ms, ms + 1};
    constexpr std::array<std::int64_t, 9> imu{-ms - 2, -ms - 1, -ms, -1, 0, 0, 1, ms, 2 * ms};
    for (std::size_t i = 0; i < image.size(); ++i) {
        match(now.unix_ns - 3 * ms, image[i], imu[i], Validity::ok);
    }
    decide(now.unix_ns - 3 * ms, Validity::unpaired);
    match(now.unix_ns - 9 * ms - 1, 0, 0, Validity::stale);
    CHECK(aligner.push(sample(Port::cloud, 0), now).empty());

    const Json expected_config{
        {"reference", "cloud"}, {"window_ns", 2'000'000}, {"max_wait_ns", 3'000'000},
        {"max_age_ns", 12'000'000}, {"diag_every_ns", 75'000'000},
        {"unique", true}, {"queue", 8}, {"queue_bytes", 4096}
    };
    CHECK(diagnostics.next_deadline() == start + 75 * ms);
    advance(diagnostics.next_deadline());
    const auto first = diagnostics.take(aligner, delivery, now.steady_ns, "running");
    CHECK(first.at("version") == 1 && first.at("run_state") == "running");
    CHECK(first.at("config") == expected_config);
    CHECK(first.at("interval_ns") == 75 * ms);
    CHECK(first.at("groups_by_state") == group_counts(9, 1, 1, 1));
    CHECK(first.at("bad_references") == 1 && emitted_members == 36);
    check_totals(first, 12, 12);
    const auto& streams = first.at("streams");
    CHECK(streams.at("cloud").at("received") == 13);
    CHECK(streams.at("cloud").at("dt_ns") == offsets(12, 0, 0, {0, 0, 12, 0, 0}));
    CHECK(streams.at("image").at("dt_ns") == offsets(10, -ms - 1, ms + 1, {1, 3, 2, 3, 1}));
    CHECK(streams.at("imu").at("dt_ns") == offsets(10, -ms - 2, 2 * ms, {2, 2, 3, 2, 1}));

    match(now.unix_ns - 3 * ms, ms, -ms, Validity::ok);
    CHECK(diagnostics.next_deadline() == start + 150 * ms);
    advance(diagnostics.next_deadline());
    const auto second = diagnostics.take(aligner, delivery, now.steady_ns, "running");
    CHECK(second.at("config") == expected_config && second.at("interval_ns") == 75 * ms);
    CHECK(second.at("groups_by_state") == group_counts(1, 0, 0, 0));
    CHECK(second.at("bad_references") == 0 && emitted_members == 39);
    check_totals(second, 1, 13);
    CHECK(second.at("streams").at("cloud").at("dt_ns") == offsets(1, 0, 0, {0, 0, 1, 0, 0}));
    CHECK(second.at("streams").at("image").at("dt_ns") == offsets(1, ms, ms, {0, 0, 0, 1, 0}));
    CHECK(second.at("streams").at("imu").at("dt_ns") == offsets(1, -ms, -ms, {0, 1, 0, 0, 0}));

    CHECK(diagnostics.next_deadline() == start + 225 * ms);
    advance(diagnostics.next_deadline());
    const auto empty = diagnostics.take(aligner, delivery, now.steady_ns, "running");
    CHECK(empty.at("config") == expected_config && empty.at("interval_ns") == 75 * ms);
    CHECK(empty.at("groups_by_state") == group_counts(0, 0, 0, 0));
    CHECK(empty.at("bad_references") == 0);
    for (const auto& stream : empty.at("streams")) {
        CHECK(stream.at("received") == 0);
        CHECK(stream.at("dt_ns") == offsets(0, nullptr, nullptr, {}));
    }
    check_totals(empty, 0, 13);
}

}  // namespace

int main() {
    periodic_diagnostics();
}
