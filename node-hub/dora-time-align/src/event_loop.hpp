#pragma once

#include "dora_time_align/aligner.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace dora_time_align {

enum class LoopEvent { stop, closed, error, idle, other };
enum class LoopExit { closed, drain_timeout };
constexpr auto stop_drain_ns = 250 * ns_per_ms;

template<class Receive, class Process, class Clock, class NextDeadline>
LoopExit read_events(Receive receive, Process process, Clock clock, NextDeadline next_deadline) {
    std::optional<std::int64_t> stop_deadline;
    while (true) {
        const auto before = clock().steady_ns;
        if (stop_deadline && before >= *stop_deadline) return LoopExit::drain_timeout;
        const auto deadline = stop_deadline ? *stop_deadline : next_deadline();
        const auto remaining = std::max<std::int64_t>(0, deadline - before);
        const auto wait_ms = remaining / ns_per_ms + (remaining % ns_per_ms != 0);
        auto event = receive(wait_ms);
        const auto now = clock();
        switch (event.first) {
            case LoopEvent::stop:
                if (!stop_deadline) stop_deadline = deadline_after(now.steady_ns, stop_drain_ns, "Stop");
                break;
            case LoopEvent::closed:
                return LoopExit::closed;
            case LoopEvent::error:
                throw std::runtime_error("Dora SDK 报告运行时 Error");
            case LoopEvent::idle:
                if (stop_deadline) break;
                [[fallthrough]];
            case LoopEvent::other:
                process(std::move(event.second), now, stop_deadline.has_value());
                break;
        }
    }
}

}  // namespace dora_time_align
