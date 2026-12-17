#include "dora_time_align/aligner.hpp"

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace dora_time_align {
namespace {

constexpr std::array<const char*, 3> port_names{"cloud", "image", "imu"};
constexpr std::array<const char*, 6> validity_names{
    "ok", "missing", "unpaired", "stale", "low_confidence", "rejected"};

std::size_t validity_index(Validity value) { return static_cast<std::size_t>(value); }

int priority(Validity value) {
    switch (value) {
        case Validity::missing: return 5;
        case Validity::unpaired: return 4;
        case Validity::stale: return 3;
        case Validity::rejected: return 2;
        case Validity::low_confidence: return 1;
        case Validity::ok: return 0;
    }
    throw std::invalid_argument("非法 validity");
}

void append(std::string& text, const std::string& item, const char* separator) {
    if (!text.empty()) text += separator;
    text += item;
}

const char* rejection_name(Rejection rejection) {
    switch (rejection) {
        case Rejection::bad_header: return "bad_header";
        case Rejection::bad_payload: return "bad_payload";
        case Rejection::placeholder: return "upstream_placeholder";
        case Rejection::future_stamp: return "future_stamp";
        case Rejection::upstream_failed: return "upstream_failed";
        case Rejection::previous_session: return "previous_session";
        case Rejection::none: return "";
    }
    return "";
}

bool valid_header(const Header& header) {
    return header.stamp_ns > 0 && !header.frame_id.empty() && !header.source.empty() &&
           header.seq >= 0 && validity_index(header.validity) < validity_names.size() &&
           (header.validity == Validity::ok || !header.reason.empty());
}

}  // namespace

const char* name(Port port) { return port_names.at(index(port)); }
const char* name(Validity value) { return validity_names.at(validity_index(value)); }

std::optional<Port> port_from_name(const std::string& id) {
    for (const auto port : ports) {
        if (id == name(port)) return port;
    }
    return std::nullopt;
}

std::optional<Validity> validity_from_name(const std::string& value) {
    for (std::size_t i = 0; i < validity_names.size(); ++i) {
        if (value == validity_names[i]) return static_cast<Validity>(i);
    }
    return std::nullopt;
}

std::int64_t deadline_after(std::int64_t now, std::int64_t duration, const char* key) {
    const auto limit = std::numeric_limits<std::int64_t>::max();
    if (now < 0 || duration < 0 || duration > limit - now) {
        throw std::overflow_error(std::string(key) + " 单调时钟截止时间超出 Int64 范围");
    }
    return now + duration;
}

std::int64_t next_sequence(std::int64_t& last) {
    if (last == std::numeric_limits<std::int64_t>::max()) {
        throw std::overflow_error("Int64 序号耗尽");
    }
    return ++last;
}

void Deviations::add(std::int64_t dt_ns) {
    min_ns = count ? std::min(min_ns, dt_ns) : dt_ns;
    max_ns = count ? std::max(max_ns, dt_ns) : dt_ns;
    ++count;
    const auto ms = ns_per_ms;
    if (dt_ns < -ms) ++bins[0];
    else if (dt_ns < 0) ++bins[1];
    else if (dt_ns == 0) ++bins[2];
    else if (dt_ns <= ms) ++bins[3];
    else ++bins[4];
}

Aligner::Aligner(Config config) : config_(config) {
    if (std::count(config.enabled.begin(), config.enabled.end(), true) < 2) {
        throw std::invalid_argument("inputs 至少要接入 cloud、image、imu 中的两路");
    }
    if (!config.enabled.at(index(config.reference))) {
        throw std::invalid_argument("REFERENCE 未接入 inputs");
    }
    if (config.window_ns < 0) throw std::invalid_argument("WINDOW_MS 必须非负");
    if (config.max_age_ns < 0) throw std::invalid_argument("MAX_AGE_MS 必须非负");
    if (config.max_wait_ns < 0) throw std::invalid_argument("MAX_WAIT_MS 必须非负");
    if (!config.queue) throw std::invalid_argument("QUEUE 必须为正");
    if (!config.queue_bytes) throw std::invalid_argument("QUEUE_BYTES 必须为正");
    if (config.diag_every_ns <= 0) throw std::invalid_argument("DIAG_EVERY_MS 必须为正");
}

std::size_t Aligner::cached(Port port) const { return streams_.at(index(port)).queue.size(); }
std::size_t Aligner::pending() const { return cached(config_.reference); }

std::optional<std::int64_t> Aligner::next_deadline() const {
    const auto& queue = streams_[index(config_.reference)].queue;
    if (queue.empty()) return std::nullopt;
    return queue.front().deadline;
}

Stats Aligner::take_stats() { return std::exchange(stats_, {}); }

Sample Aligner::pop_reference() {
    auto& queue = streams_[index(config_.reference)].queue;
    auto sample = std::move(queue.front().sample);
    bytes_ -= sample.retained_bytes;
    queue.pop_front();
    return sample;
}

void Aligner::decide_due(Clocks now, std::vector<Group>& groups) {
    while (const auto deadline = next_deadline()) {
        if (*deadline > now.steady_ns) break;
        groups.push_back(decide(pop_reference(), now));
    }
}

void Aligner::decide_all(Clocks now, std::vector<Group>& groups) {
    while (pending()) groups.push_back(decide(pop_reference(), now));
}

void Aligner::evict(Port port) {
    auto& queue = streams_[index(port)].queue;
    bytes_ -= queue.front().sample.retained_bytes;
    queue.pop_front();
    ++stats_.streams[index(port)].evicted;
}

void Aligner::make_room(Incoming& incoming, Clocks now, std::vector<Group>& groups) {
    const auto port = incoming.port;
    const auto bytes = incoming.entry->sample.retained_bytes;
    const auto over_bytes = [&] { return bytes > config_.queue_bytes - bytes_; };
    while (pending() && (cached(port) >= config_.queue || over_bytes())) {
        ++stats_.pressure_decisions;
        groups.push_back(decide(pop_reference(), now, &incoming));
        if (!incoming.entry) return;
    }
    if (cached(port) >= config_.queue) evict(port);
    while (over_bytes()) {
        std::optional<Port> oldest;
        for (const auto candidate : ports) {
            const auto& queue = streams_[index(candidate)].queue;
            if (candidate == config_.reference || queue.empty()) continue;
            if (!oldest || queue.front().sample.header.stamp_ns <
                               streams_[index(*oldest)].queue.front().sample.header.stamp_ns) {
                oldest = candidate;
            }
        }
        if (!oldest) throw std::logic_error("缓存字节计数与队列不一致");
        evict(*oldest);
    }
}

std::vector<Group> Aligner::push(Input input, Clocks now) {
    auto groups = tick(now);
    const auto port = input.port;
    const auto i = index(port);
    if (!config_.enabled.at(i)) throw std::invalid_argument("收到未接线的端口");

    auto& stream = streams_[i];
    auto& stats = stats_.streams[i];
    stream.seen = true;
    ++stats.received;
    auto& sample = input.sample;
    if (stream.failed) {
        input.rejection = Rejection::upstream_failed;
        input.detail.clear();
    }
    if (input.rejection == Rejection::none) {
        if (!valid_header(sample.header)) input.rejection = Rejection::bad_header;
        else if (sample.header.stamp_ns > now.unix_ns) input.rejection = Rejection::future_stamp;
        else if (sample.header.stamp_ns <= stream.restart_stamp_ns) input.rejection = Rejection::previous_session;
    }

    if (input.rejection != Rejection::none) {
        ++stats.rejected;
        if (port == config_.reference) ++stats_.bad_references;
        switch (input.rejection) {
            case Rejection::bad_header: ++stats.bad_header; break;
            case Rejection::bad_payload: ++stats.bad_payload; break;
            case Rejection::placeholder: ++stats.placeholder; break;
            case Rejection::future_stamp: ++stats.future_stamp; break;
            case Rejection::upstream_failed:
            case Rejection::previous_session: ++stats.outside_session; break;
            case Rejection::none: break;
        }
        stream.unavailable = rejection_name(input.rejection);
        if (!input.detail.empty()) stream.unavailable += " (" + input.detail.substr(0, 256) + ")";
        stats.last_rejection = stream.unavailable;
        return groups;
    }

    const auto arrival = next_sequence(arrival_);
    const bool reference = port == config_.reference;
    if (reference) ++stats_.valid_references;
    if (sample.header.validity == Validity::ok) sample.header.reason.clear();
    const auto bytes = sample.retained_bytes;
    stats.peak_retained_bytes = std::max(stats.peak_retained_bytes, bytes);
    const bool oversized = bytes > config_.queue_bytes;
    if (oversized) {
        ++stats.over_budget;
        if (!reference) {
            ++stats.rejected;
            stream.unavailable = stats.last_rejection = "over_budget";
            return groups;
        }
        stats_.pressure_decisions += pending() + 1;
    }
    if (reference && (oversized || !config_.max_wait_ns)) {
        decide_all(now, groups);
        groups.push_back(decide(std::move(sample), now));
        stream.unavailable.clear();
        return groups;
    }

    const auto deadline = reference ? deadline_after(now.steady_ns, config_.max_wait_ns, "MAX_WAIT_MS") : 0;
    // 在预算之外仅查看当前输入。提前结算可以直接消费它或继续留存它。
    Incoming incoming{port, Entry{std::move(sample), arrival, deadline}};
    make_room(incoming, now, groups);
    stream.unavailable.clear();
    if (!incoming.entry) return groups;
    auto& entry = *incoming.entry;
    if (reference) {
        stream.queue.push_back(std::move(entry));
    } else {
        const auto key = [](const Entry& item) {
            return std::tie(item.sample.header.stamp_ns, item.sample.header.seq, item.arrival);
        };
        const auto position = std::upper_bound(stream.queue.begin(), stream.queue.end(), entry,
            [&](const Entry& left, const Entry& right) { return key(left) < key(right); });
        stream.queue.insert(position, std::move(entry));
    }
    bytes_ += bytes;
    return groups;
}

std::vector<Group> Aligner::tick(Clocks now) {
    std::vector<Group> groups;
    decide_due(now, groups);
    return groups;
}

std::vector<Group> Aligner::upstream_failed(Mask affected, Clocks now) {
    return change_session(affected, now, true);
}

std::vector<Group> Aligner::reset(Mask affected, Clocks now) {
    ++stats_.session_resets;
    return change_session(affected, now, false);
}

std::vector<Group> Aligner::change_session(Mask affected, Clocks now, bool failed) {
    std::vector<Group> groups;
    if (std::none_of(affected.begin(), affected.end(), [](bool port) { return port; })) return groups;
    decide_all(now, groups);
    const bool reference_restarted = !failed && affected[index(config_.reference)];
    for (const auto port : ports) {
        const auto i = index(port);
        auto& stream = streams_[i];
        if (affected[i] || reference_restarted) {
            for (const auto& entry : stream.queue) bytes_ -= entry.sample.retained_bytes;
            stream.queue.clear();
        }
        if (!affected[i]) continue;
        stream.failed = failed;
        stream.restart_stamp_ns = failed ? 0 : now.unix_ns;
        if (!failed) stream.seen = false;
        stream.unavailable = failed ? "upstream_failed" : "";
    }
    return groups;
}

std::vector<Group> Aligner::finish(Clocks now) {
    std::vector<Group> groups;
    decide_all(now, groups);
    clear();
    return groups;
}

std::size_t Aligner::cancel() {
    const auto count = pending();
    clear();
    return count;
}

void Aligner::clear() {
    for (auto& stream : streams_) stream.queue.clear();
    bytes_ = 0;
}

Group Aligner::decide(Sample reference, Clocks now, Incoming* incoming) {
    Group group;
    group.set_seq = next_sequence(set_seq_);
    group.ref_stamp_ns = reference.header.stamp_ns;
    auto stamp = group.ref_stamp_ns;
    std::set<std::string> sources;
    std::string reason;

    for (const auto port : ports) {
        const auto i = index(port);
        if (!config_.enabled[i]) continue;
        auto& stream = streams_[i];
        auto& member = group.members[i].emplace();
        if (port == config_.reference) {
            member.input = std::move(reference);
        } else {
            // 正 Int64 采集时间的差值可以安全取绝对值。
            const auto rank = [&](const Entry& entry) {
                const auto& header = entry.sample.header;
                const auto dt = header.stamp_ns - group.ref_stamp_ns;
                return std::tuple{dt < 0 ? -dt : dt, header.stamp_ns, header.seq, entry.arrival};
            };
            auto chosen = stream.queue.end();
            for (auto it = stream.queue.begin(); it != stream.queue.end(); ++it) {
                if (it->sample.header.stamp_ns - group.ref_stamp_ns > config_.window_ns) break;
                if (std::get<0>(rank(*it)) <= config_.window_ns &&
                    (chosen == stream.queue.end() || rank(*it) < rank(*chosen))) {
                    chosen = it;
                }
            }
            if (incoming && incoming->port == port && incoming->entry &&
                std::get<0>(rank(*incoming->entry)) <= config_.window_ns &&
                (chosen == stream.queue.end() || rank(*incoming->entry) < rank(*chosen))) {
                member.input = incoming->entry->sample;
                if (config_.unique) incoming->entry.reset();
            } else if (chosen != stream.queue.end()) {
                member.input = chosen->sample;
                if (config_.unique) {
                    bytes_ -= chosen->sample.retained_bytes;
                    stream.queue.erase(chosen);
                }
            }
        }

        Validity state = Validity::ok;
        std::string detail;
        if (member.input) {
            const auto& header = member.input->header;
            stamp = std::min(stamp, header.stamp_ns);
            sources.insert(header.source);
            member.header.frame_id = header.frame_id;
            member.header.child_frame = header.child_frame;
            member.dt_ns = header.stamp_ns - group.ref_stamp_ns;
            stats_.streams[i].dt.add(member.dt_ns);

            if (header.stamp_ns > now.unix_ns) {
                state = Validity::rejected;
                append(detail, "clock_rollback", ", ");
            } else if (now.unix_ns - header.stamp_ns > config_.max_age_ns) {
                state = Validity::stale;
                append(detail, "age_exceeded", ", ");
            }
            if (header.validity != Validity::ok) {
                if (priority(header.validity) > priority(state)) state = header.validity;
                append(detail, std::string(name(header.validity)) + " (" + header.reason + ")", ", ");
            }
        } else {
            member.header.frame_id = "none";
            state = stream.seen ? Validity::unpaired : Validity::missing;
            detail = stream.seen ? "no_candidate_in_window" : "no_input_received";
            if (!stream.unavailable.empty()) append(detail, stream.unavailable, ", ");
        }
        if (priority(state) > priority(group.validity)) group.validity = state;
        if (!detail.empty()) append(reason, std::string(name(port)) + "=" + detail, " | ");
    }

    std::string source;
    for (const auto& item : sources) append(source, item, "+");
    for (const auto port : ports) {
        auto& member = group.members[index(port)];
        if (!member) continue;
        member->header.stamp_ns = stamp;
        member->header.source = source;
        member->header.seq = next_sequence(header_seq_[index(port)]);
        member->header.validity = group.validity;
        member->header.reason = reason;
    }
    ++stats_.states[validity_index(group.validity)];
    ++stats_.decided;
    return group;
}

}  // namespace dora_time_align
