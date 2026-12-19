#pragma once
#include "transport.hpp"
#include <functional>
#include <optional>
#include <stdexcept>

namespace distortion {
using Kind = DoraEventType;
struct Event {
    Kind kind;
    Ns arrival;
    std::optional<Input> input;
};

struct DrainTimeout : std::runtime_error {
    DrainTimeout()
        : std::runtime_error("drain_timeout: no AllInputsClosed within 250 ms of Stop") {}
};
struct Stream {
    std::function<Event(uint64_t)> read;
    std::function<Ns()> clock = now;
    std::function<void(Ns)> pause;
    std::optional<Ns> drain_end;
    void check_budget(Ns tick) const;
    Event next(Ns deadline);
};
Stream sdk_stream(DoraNode &node);
using Output = std::function<void(std::string, const Array &, Meta)>;
void run_node(Stream stream, const Config &cfg, const Output &output);
} // namespace distortion
