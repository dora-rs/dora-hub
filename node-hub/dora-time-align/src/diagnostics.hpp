#pragma once

#include "delivery.hpp"

#include <nlohmann/json.hpp>

#include <utility>

namespace dora_time_align {

class Diagnostics {
    using Json = nlohmann::json;

public:
    Diagnostics(Config config, std::int64_t start) : config_(config), interval_start_(start) {}

    std::int64_t next_deadline() const {
        return deadline_after(interval_start_, config_.diag_every_ns, "DIAG_EVERY_MS");
    }

    void input_closed() { ++input_closures_; }

    void upstream_failed(std::string detail) {
        ++upstream_failures_;
        last_upstream_failure_ = std::move(detail);
    }

    Json take(Aligner& aligner, Delivery& delivery, std::int64_t now, const char* state) {
        const auto stats = aligner.take_stats();
        const auto& cfg = config_;
        Json streams = Json::object();
        for (const auto port : ports) {
            const auto i = index(port);
            if (!cfg.enabled[i]) continue;
            const auto& s = stats.streams[i];
            streams[name(port)] = {
                {"received", s.received}, {"rejected", s.rejected}, {"bad_header", s.bad_header},
                {"bad_payload", s.bad_payload}, {"placeholder", s.placeholder},
                {"future_stamp", s.future_stamp}, {"outside_session", s.outside_session},
                {"peak_retained_bytes", s.peak_retained_bytes}, {"over_budget", s.over_budget}, {"evicted", s.evicted},
                {"last_rejection", s.last_rejection}, {"cached", aligner.cached(port)},
                {"dt_ns", {{"count", s.dt.count}, {"min", s.dt.count ? Json(s.dt.min_ns) : Json(nullptr)},
                           {"max", s.dt.count ? Json(s.dt.max_ns) : Json(nullptr)}, {"bins", s.dt.bins}}}
            };
        }
        Json states = {{"paired", stats.states[0]}};
        for (std::size_t i = 1; i < stats.states.size(); ++i) {
            states[name(static_cast<Validity>(i))] = stats.states[i];
        }
        total_references_ += stats.valid_references;
        total_decided_ += stats.decided;
        total_delivery_.complete += delivery.complete;
        total_delivery_.partial_failure += delivery.partial_failure;
        total_delivery_.total_failure += delivery.total_failure;
        total_delivery_.cancelled += delivery.cancelled;

        return {
            {"version", 1}, {"run_state", state}, {"interval_ns", now - std::exchange(interval_start_, now)},
            {"config", {{"reference", name(cfg.reference)}, {"window_ns", cfg.window_ns},
                        {"max_age_ns", cfg.max_age_ns}, {"max_wait_ns", cfg.max_wait_ns},
                        {"unique", cfg.unique}, {"queue", cfg.queue}, {"queue_bytes", cfg.queue_bytes},
                        {"diag_every_ns", cfg.diag_every_ns}}},
            {"streams", streams}, {"groups_by_state", states},
            {"valid_references", stats.valid_references}, {"bad_references", stats.bad_references},
            {"pending", aligner.pending()}, {"cached_bytes", aligner.cached_bytes()},
            {"decided", stats.decided}, {"pressure_decisions", stats.pressure_decisions},
            {"session_resets", stats.session_resets}, {"input_closures", std::exchange(input_closures_, 0)},
            {"upstream_failures", std::exchange(upstream_failures_, 0)},
            {"last_upstream_failure", std::exchange(last_upstream_failure_, {})},
            {"delivery", delivery_json(std::exchange(delivery, {}))},
            {"totals", {{"valid_references", total_references_}, {"decided", total_decided_},
                        {"delivery", delivery_json(total_delivery_)}}}
        };
    }

private:
    static Json delivery_json(const Delivery& stats) {
        return {{"complete", stats.complete}, {"partial_failure", stats.partial_failure},
                {"total_failure", stats.total_failure}, {"cancelled", stats.cancelled}};
    }

    Config config_;
    Delivery total_delivery_;
    std::uint64_t total_references_{};
    std::uint64_t total_decided_{};
    std::uint64_t input_closures_{};
    std::uint64_t upstream_failures_{};
    std::string last_upstream_failure_;
    std::int64_t interval_start_{};
};

}  // namespace dora_time_align
