#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dora_time_align {

enum class Port { cloud, image, imu };
constexpr std::array<Port, 3> ports{Port::cloud, Port::image, Port::imu};
constexpr std::size_t index(Port port) { return static_cast<std::size_t>(port); }
const char* name(Port port);
std::optional<Port> port_from_name(const std::string& id);

enum class Validity { ok, missing, unpaired, stale, low_confidence, rejected };
const char* name(Validity value);
std::optional<Validity> validity_from_name(const std::string& value);

using Mask = std::array<bool, ports.size()>;
constexpr std::int64_t ns_per_ms = 1'000'000;
std::int64_t deadline_after(std::int64_t now, std::int64_t duration, const char* key = "deadline");
std::int64_t next_sequence(std::int64_t& last);

struct Config {
    Mask enabled{};
    Port reference = Port::cloud;
    std::int64_t window_ns = 20 * ns_per_ms;
    std::int64_t max_age_ns = 100 * ns_per_ms;
    std::int64_t max_wait_ns = 40 * ns_per_ms;
    bool unique = true;
    std::size_t queue = 16;
    std::uint64_t queue_bytes = 67'108'864;
    std::int64_t diag_every_ns = 1000 * ns_per_ms;
};

struct Clocks {
    std::int64_t unix_ns;
    std::int64_t steady_ns;
};

struct Header {
    std::int64_t stamp_ns{};
    std::string frame_id;
    std::string source;
    std::int64_t seq{};
    Validity validity = Validity::ok;
    std::string reason;
    std::optional<std::string> child_frame;
};

struct Sample {
    Header header;
    std::shared_ptr<const void> payload;
    std::uint64_t retained_bytes{};
};

enum class Rejection { none, bad_header, bad_payload, placeholder, future_stamp, upstream_failed, previous_session };

struct Input {
    Port port;
    Sample sample;
    Rejection rejection = Rejection::none;
    std::string detail;
};

struct Member {
    Header header;
    std::optional<Sample> input;
    std::int64_t dt_ns{};
};

struct Group {
    std::int64_t set_seq{};
    std::int64_t ref_stamp_ns{};
    Validity validity = Validity::ok;
    std::array<std::optional<Member>, ports.size()> members;
};

struct Deviations {
    std::uint64_t count{};
    std::int64_t min_ns{};
    std::int64_t max_ns{};
    std::array<std::uint64_t, 5> bins{};
    void add(std::int64_t dt_ns);
};

struct PortStats {
    std::uint64_t received{};
    std::uint64_t rejected{};
    std::uint64_t bad_header{};
    std::uint64_t bad_payload{};
    std::uint64_t placeholder{};
    std::uint64_t future_stamp{};
    std::uint64_t outside_session{};
    std::uint64_t peak_retained_bytes{};
    std::uint64_t over_budget{};
    std::uint64_t evicted{};
    std::string last_rejection;
    Deviations dt;
};

struct Stats {
    std::array<PortStats, ports.size()> streams;
    std::array<std::uint64_t, 6> states{};
    std::uint64_t valid_references{};
    std::uint64_t bad_references{};
    std::uint64_t decided{};
    std::uint64_t pressure_decisions{};
    std::uint64_t session_resets{};
};

class Aligner {
public:
    explicit Aligner(Config config);

    std::vector<Group> push(Input input, Clocks now);
    std::vector<Group> tick(Clocks now);
    std::vector<Group> upstream_failed(Mask affected, Clocks now);
    std::vector<Group> reset(Mask affected, Clocks now);
    std::vector<Group> finish(Clocks now);
    std::size_t cancel();

    std::optional<std::int64_t> next_deadline() const;
    std::size_t pending() const;
    std::size_t cached(Port port) const;
    std::uint64_t cached_bytes() const { return bytes_; }
    Stats take_stats();

private:
    struct Entry {
        Sample sample;
        std::int64_t arrival{};
        std::int64_t deadline{};
    };

    struct Incoming {
        Port port;
        std::optional<Entry> entry;
    };

    struct Stream {
        std::deque<Entry> queue;
        bool seen{};
        bool failed{};
        std::int64_t restart_stamp_ns{};
        std::string unavailable;
    };

    void decide_due(Clocks now, std::vector<Group>& groups);
    void decide_all(Clocks now, std::vector<Group>& groups);
    Group decide(Sample reference, Clocks now, Incoming* incoming = nullptr);
    std::vector<Group> change_session(Mask affected, Clocks now, bool failed);
    Sample pop_reference();
    void evict(Port port);
    void make_room(Incoming& incoming, Clocks now, std::vector<Group>& groups);
    void clear();

    Config config_;
    std::array<Stream, ports.size()> streams_;
    Stats stats_;
    std::uint64_t bytes_{};
    std::int64_t arrival_{};
    std::int64_t set_seq_{};
    std::array<std::int64_t, ports.size()> header_seq_{};
};

}  // namespace dora_time_align
