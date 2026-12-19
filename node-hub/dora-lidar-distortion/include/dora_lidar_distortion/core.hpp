#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace distortion {
using Ns = int64_t;
using Vec = std::array<double, 3>;
using Quat = std::array<double, 4>; // xyzw
using Times = std::vector<Ns>;
using Samples = std::map<Ns, Vec>;
constexpr Ns ms = 1000000;
struct Cloud {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> points;
};
struct Key {
    std::string source, frame;
    Ns stamp = 0, seq = 0;
    bool operator<(const Key &b) const {
        return std::tie(stamp, seq, source, frame) < std::tie(b.stamp, b.seq, b.source, b.frame);
    }
};
struct Config {
    std::string lidar, imu;
    Quat mounting{0, 0, 0, 1};
    Ns scan = 200 * ms, gap = 20 * ms, wait = 200 * ms, period = 1000 * ms;
    size_t frames = 8, samples = 4096, bytes = 67108864;
};
struct Result {
    Key key;
    std::string code, reason;
    std::optional<Cloud> cloud;
    Ns end = 0, left = 0, right = 0, wait = 0, imu_wait = 0, core = 0;
    size_t invalid = 0;
    bool timeout = false;
};
Ns now();
void check_offset(Ns stamp, Ns offset, Ns limit);
// Empty status means covered. Bounds are original sample timestamps.
std::string coverage(const Samples &, Ns start, Ns end, Ns gap, Ns &left, Ns &right);
size_t correct(Cloud &, const Times &, const Samples &, Ns stamp, const Config &);

enum class Port { Cloud, PointTime, Imu };

class Queue {
  public:
    using Sink = std::function<void(Result)>;
    Queue(Config config, Sink sink) : cfg(std::move(config)), emit(std::move(sink)) {}
    void push(Key, std::optional<Cloud>, std::optional<Times>, Ns arrival);
    void sample(Key, Vec, Ns arrival);
    void reject(Key, Port, std::string code, std::string reason, Ns arrival);
    void poll(Ns tick, bool drain = false);
    void restart();
    Ns deadline(Ns next) const;
    size_t available() const { return cfg.bytes - bytes; }
    size_t pending() const { return frames.size(); }
    size_t retained() const { return bytes; }
    uint64_t evictions() const { return evicted; }
    size_t count() const { return samples.size(); }
    const std::string &imu_source() const { return source; }

  private:
    struct Frame {
        Ns first = 0, end = 0, paired = 0;
        std::optional<Cloud> cloud;
        std::optional<Times> times;
        size_t size = 0;
    };
    Config cfg;
    Sink emit;
    std::map<Key, Frame> frames;
    Samples samples;
    std::string source;
    size_t bytes = 0;
    uint64_t evicted = 0;
    std::set<Key> decided;
    std::deque<Key> history;
    bool duplicate(const Key &, Port, const std::string &reason);
    void finish(Result);
    void examine(Ns tick, bool drain);
};
} // namespace distortion
