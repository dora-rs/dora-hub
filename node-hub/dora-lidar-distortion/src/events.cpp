#include "events.hpp"
#include <algorithm>
#include <chrono>
#include <thread>
#include <utility>

namespace distortion {
Stream sdk_stream(DoraNode &node) {
    return {[&node](uint64_t wait_ms) {
                auto raw = next_event_timeout(node.events, wait_ms);
                Event e{event_type(raw), now(), {}};
                if (e.kind == Kind::Input)
                    e.input = receive(std::move(raw));
                return e;
            },
            now,
            [](Ns delay) { std::this_thread::sleep_for(std::chrono::nanoseconds(delay)); },
            {}};
}

void Stream::check_budget(Ns tick) const {
    if (drain_end && tick >= *drain_end)
        throw DrainTimeout();
}

// Stop has priority over scheduled inputs. Only AllInputsClosed confirms
// that the SDK has no more buffered messages to deliver.
Event Stream::next(Ns deadline) {
    for (;;) {
        const Ns tick = clock();
        check_budget(tick);
        if (tick >= deadline)
            return {Kind::Timeout, tick, {}};
        Ns wait_ms = (deadline - tick + ms - 1) / ms;
        if (drain_end)
            wait_ms = std::min(wait_ms, (*drain_end - tick) / ms);
        auto e = read(wait_ms);
        check_budget(e.arrival);
        if (e.kind == Kind::Stop && !drain_end) {
            drain_end = e.arrival + 250 * ms;
            continue;
        }
        if (e.kind == Kind::InputClosed)
            continue;
        if (e.kind != Kind::Stop && e.kind != Kind::Empty && e.kind != Kind::Timeout)
            return e;
        // Back off on immediate idle results, including a final sub-ms probe.
        const Ns end = std::min(deadline, drain_end.value_or(deadline));
        const Ns remaining = end - clock();
        if (remaining > 0 && (wait_ms == 0 || e.arrival - tick < ms))
            pause(std::min(ms, remaining));
    }
}
} // namespace distortion
