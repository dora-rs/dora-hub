#include "diagnostics.hpp"
#include "event_loop.hpp"
#include "transport.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace dora_time_align {
namespace {

using Json = nlohmann::json;

std::string env(const char* key, const char* fallback) {
    const auto* value = std::getenv(key);
    return value ? value : fallback;
}

std::uint64_t read_number(const char* key, const char* fallback, std::uint64_t min, std::uint64_t max) {
    const auto text = env(key, fallback);
    const auto* end = text.data() + text.size();
    std::uint64_t value{};
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < min || value > max) {
        throw std::invalid_argument(std::string(key) + " 必须是范围内的十进制整数");
    }
    return value;
}

std::int64_t duration(const char* key, const char* fallback, std::int64_t min_ms = 0) {
    const auto value = read_number(key, fallback, min_ms, std::numeric_limits<std::int64_t>::max() / ns_per_ms);
    return static_cast<std::int64_t>(value) * ns_per_ms;
}

struct Startup {
    Config config;
    std::map<std::string, Mask> upstream;
};

Startup startup(const DoraNode& node) {
    const auto descriptor = Json::parse(std::string(node_config_json(node.send_output)), nullptr, false);
    if (!descriptor.is_object() || !descriptor.contains("inputs") ||
        !descriptor["inputs"].is_object() || !descriptor.contains("outputs") ||
        !descriptor["outputs"].is_array()) {
        throw std::invalid_argument("node_config_json 未返回有效的 inputs 和 outputs");
    }
    Startup result;
    auto& cfg = result.config;
    const auto reference = port_from_name(env("REFERENCE", "cloud"));
    if (!reference) throw std::invalid_argument("REFERENCE 只能是 cloud、image 或 imu");
    cfg.reference = *reference;
    cfg.window_ns = duration("WINDOW_MS", "20");
    cfg.max_age_ns = duration("MAX_AGE_MS", "100");
    cfg.max_wait_ns = duration("MAX_WAIT_MS", "40");
    cfg.diag_every_ns = duration("DIAG_EVERY_MS", "1000", 1);
    const auto unique = env("UNIQUE", "true");
    if (unique != "true" && unique != "false") throw std::invalid_argument("UNIQUE 只能是 true 或 false");
    cfg.unique = unique == "true";
    cfg.queue = read_number("QUEUE", "16", 1, std::numeric_limits<std::size_t>::max());
    cfg.queue_bytes = read_number("QUEUE_BYTES", "67108864", 1, std::numeric_limits<std::uint64_t>::max());

    const auto outputs = descriptor["outputs"].get<std::set<std::string>>();
    if (!outputs.count("diag")) throw std::invalid_argument("outputs 缺少 diag");
    for (const auto& input : descriptor["inputs"].items()) {
        const auto port = port_from_name(input.key());
        if (!port) throw std::invalid_argument("inputs 不支持端口 " + input.key());
        if (!outputs.count(input.key())) throw std::invalid_argument("outputs 缺少 " + input.key());
        cfg.enabled[index(*port)] = true;

        const auto& spec = input.value();
        const auto& mapping = spec.is_object() && spec.contains("source") ? spec["source"] : spec;
        if (!mapping.is_string()) throw std::invalid_argument("inputs." + input.key() + " 缺少 source");
        const auto source = mapping.get<std::string>();
        const auto slash = source.find('/');
        if (slash == std::string::npos) throw std::invalid_argument("inputs." + input.key() + " 的 source 缺少上游节点");
        result.upstream[source.substr(0, slash)][index(*port)] = true;
    }
    const auto now = clocks().steady_ns;
    deadline_after(now, cfg.max_wait_ns, "MAX_WAIT_MS");
    deadline_after(now, cfg.diag_every_ns, "DIAG_EVERY_MS");
    return result;
}

LoopEvent loop_event(DoraEventType type) {
    switch (type) {
        case DoraEventType::Stop: return LoopEvent::stop;
        case DoraEventType::AllInputsClosed: return LoopEvent::closed;
        case DoraEventType::Error: return LoopEvent::error;
        case DoraEventType::Timeout:
        case DoraEventType::Empty: return LoopEvent::idle;
        default: return LoopEvent::other;
    }
}

class Node {
public:
    Node(DoraNode dora, Startup setup)
        : dora_(std::move(dora)), setup_(std::move(setup)), aligner_(setup_.config),
          diagnostics_(setup_.config, clocks().steady_ns) {}

    int run() {
        const char* state = "error";
        int status = 1;
        try {
            const auto end = events();
            if (end == LoopExit::closed) {
                publish(aligner_.finish(clocks()));
                state = "finished";
            } else {
                delivery_.cancelled += aligner_.cancel();
                state = "stopped";
            }
            status = 0;
        } catch (const std::exception& error) {
            delivery_.cancelled += aligner_.cancel();
            std::cerr << "dora-time-align: " << error.what() << '\n';
        }
        try {
            emit_diagnostic(clocks(), state);
        } catch (const std::exception& error) {
            std::cerr << "diag: " << error.what() << '\n';
            return 1;
        }
        return status;
    }

private:
    LoopExit events() {
        const auto receive = [&](std::uint64_t wait_ms) {
            auto event = next_event_timeout(dora_.events, wait_ms);
            return std::pair{loop_event(event_type(event)), std::move(event)};
        };
        const auto process = [&](rust::Box<DoraEvent> event, Clocks now, bool draining) {
            process_event(std::move(event), now);
            if (!draining && now.steady_ns >= diagnostics_.next_deadline()) {
                emit_diagnostic(now, "running");
            }
        };
        const auto next_deadline = [&] {
            const auto next_diag = diagnostics_.next_deadline();
            return std::min(next_diag, aligner_.next_deadline().value_or(next_diag));
        };
        return read_events(receive, process, clocks, next_deadline);
    }

    void process_event(rust::Box<DoraEvent> event, Clocks now) {
        publish(aligner_.tick(now));
        switch (event_type(event)) {
            case DoraEventType::Input: {
                auto arrow = receive_arrow(std::move(event));
                const auto port = port_from_name(arrow.id);
                if (!port) throw std::runtime_error("收到未知输入端口 " + arrow.id);
                publish(aligner_.push(decode(*port, std::move(arrow), now), now));
                break;
            }
            case DoraEventType::NodeRestarted: {
                const auto id = std::string(event_as_node_restarted(std::move(event)));
                const auto source = setup_.upstream.find(id);
                if (source != setup_.upstream.end()) publish(aligner_.reset(source->second, now));
                break;
            }
            case DoraEventType::NodeFailed: {
                const auto failure = event_as_node_failed(std::move(event));
                const std::string id(failure.source_node_id);
                diagnostics_.upstream_failed(id + "=" + std::string(failure.error).substr(0, 256));
                Mask affected{};
                const auto source = setup_.upstream.find(id);
                if (source != setup_.upstream.end()) {
                    for (const auto& input : failure.affected_input_ids) {
                        const auto port = port_from_name(std::string(input));
                        if (port && source->second[index(*port)]) affected[index(*port)] = true;
                    }
                    if (failure.affected_input_ids.empty()) affected = source->second;
                }
                publish(aligner_.upstream_failed(affected, now));
                break;
            }
            case DoraEventType::InputClosed:
                // v1.2.0 不公开关闭事件的端口 ID。保留缓存，继续监测截止时间。
                diagnostics_.input_closed();
                break;
            default:
                break;
        }
    }

    void publish(const std::vector<Group>& groups) {
        const auto send = [&](const Group& group, Port port, const Member& member) {
            const auto absent = member.input ? nullptr : empty_payload(port);
            const auto& array = absent ? *absent : member_array(member);
            send_arrow(dora_.send_output, name(port), array, member_metadata(group, member));
        };
        const auto report = [](auto seq, const auto& succeeded, const auto& failed) {
            std::cerr << Json{{"set_seq", seq}, {"succeeded", succeeded}, {"failed", failed}}.dump() << '\n';
        };
        if (!deliver(groups, delivery_, send, report)) throw std::runtime_error("输出组发送失败");
    }

    void emit_diagnostic(Clocks now, const char* state) {
        const auto diag = diagnostics_.take(aligner_, delivery_, now.steady_ns, state)
                             .dump(-1, ' ', false, Json::error_handler_t::replace);
        auto meta = new_metadata();
        write_header(*meta, Header{now.unix_ns, "none", "dora-time-align", next_sequence(diag_seq_),
                                   Validity::ok, {}, {}});
        try {
            send_arrow(dora_.send_output, "diag", *bytes_array(diag), std::move(meta));
        } catch (const std::exception&) {
            std::cerr << diag << '\n';
            throw;
        }
    }

    DoraNode dora_;
    Startup setup_;
    Aligner aligner_;
    Delivery delivery_;
    Diagnostics diagnostics_;
    std::int64_t diag_seq_{};
};

}  // namespace
}  // namespace dora_time_align

int main() {
    try {
        auto node = init_dora_node();
        auto setup = dora_time_align::startup(node);
        return dora_time_align::Node(std::move(node), std::move(setup)).run();
    } catch (const std::exception& error) {
        std::cerr << "dora-time-align: " << error.what() << '\n';
        return 1;
    }
}
