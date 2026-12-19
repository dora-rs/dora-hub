#include "transport.hpp"
#include <arrow/c/bridge.h>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>

namespace distortion {
namespace {
struct Bridge {
    ArrowArray array{};
    ArrowSchema schema{};
    Bridge() = default;
    Bridge(const Bridge &) = delete;
    ~Bridge() {
        if (array.release)
            array.release(&array);
        if (schema.release)
            schema.release(&schema);
    }
    uint8_t *data() { return reinterpret_cast<uint8_t *>(&array); }
    uint8_t *type() { return reinterpret_cast<uint8_t *>(&schema); }
};
void ensure(bool condition, const std::string &message) {
    if (!condition)
        throw std::invalid_argument(message);
}
void check(const arrow::Status &status) {
    if (!status.ok())
        throw std::runtime_error(status.ToString());
}
template <typename T> T unwrap(arrow::Result<T> result) {
    check(result.status());
    return std::move(result).ValueUnsafe();
}
std::string required(const char *name) {
    auto v = std::getenv(name);
    ensure(v && *v, std::string("missing ") + name);
    return v;
}
Ns number(const char *name, Ns fallback, Ns cap) {
    auto v = std::getenv(name);
    if (!v)
        return fallback;
    Ns n = 0;
    auto end = v + std::strlen(v);
    auto result = std::from_chars(v, end, n);
    ensure(result.ec == std::errc{} && result.ptr == end && n > 0 && n <= cap, name);
    return n;
}
bool valid_name(const std::string &s) {
    return !s.empty() && s.size() <= 256 &&
           std::none_of(s.begin(), s.end(), [](unsigned char c) { return c <= 32 || c == 127; });
}
} // namespace
Config settings() {
    Config c;
    c.lidar = required("LIDAR_FRAME");
    c.imu = required("IMU_FRAME");
    ensure(valid_name(c.lidar) && valid_name(c.imu), "invalid frame name");
    auto raw = required("Q_LIDAR_FROM_IMU_XYZW");
    const char *p = raw.data();
    const char *end = p + raw.size();
    double norm = 0;
    for (int i = 0; i < 4; ++i) {
        auto &x = c.mounting[i];
        auto r = std::from_chars(p, end, x);
        ensure(r.ec == std::errc{} && std::isfinite(x) &&
                   (i == 3 ? r.ptr == end : r.ptr < end && *r.ptr == ','),
               "invalid xyzw");
        p = r.ptr + (i < 3);
        norm += x * x;
    }
    ensure(std::abs(norm - 1) <= 1e-5, "expected unit quaternion");
    for (auto &x : c.mounting)
        x /= std::sqrt(norm);
    c.scan = number("MAX_SCAN_MS", 200, 60000) * ms;
    c.gap = number("MAX_IMU_GAP_MS", 20, 60000) * ms;
    c.wait = number("WAIT_MS", 200, 60000) * ms;
    c.period = number("DIAG_EVERY_MS", 1000, 60000) * ms;
    c.frames = number("QUEUE_FRAMES", 8, 4096);
    c.samples = number("MAX_IMU_SAMPLES", 4096, 1000000);
    c.bytes = number("QUEUE_BYTES", 67108864, 2147483648LL);
    return c;
}
void wiring(const Json &j) {
    for (auto port : {"point_time", "cloud", "imu"})
        ensure(j.at("inputs").contains(port), std::string("missing required input ") + port);
    ensure(j.at("inputs").size() == 3, "unknown input");
    auto outputs = j.at("outputs").get<std::set<std::string>>();
    for (auto port : {"cloud", "diag"})
        ensure(outputs.count(port), std::string("missing output ") + port);
}
Input receive(rust::Box<DoraEvent> event) {
    Bridge b;
    auto info = event_as_arrow_input_with_info(std::move(event), b.data(), b.type());
    if (!info.error.empty())
        throw std::runtime_error(std::string(info.error));
    return {std::string(info.id), std::move(info.metadata),
            unwrap(arrow::ImportArray(&b.array, &b.schema))};
}
void checked(DoraResult r) {
    if (!r.error.empty())
        throw std::runtime_error(std::string(r.error));
}
void send(DoraNode &n, std::string port, const Array &array, Meta m) {
    Bridge b;
    check(arrow::ExportArray(*array, &b.array, &b.schema));
    checked(send_arrow_output(n.send_output, rust::String(port), b.data(), b.type(), std::move(m)));
}
Meta header(const Key &k) {
    auto m = new_metadata();
    m->set_int("stamp_ns", k.stamp);
    m->set_int("header_seq", k.seq);
    m->set_string("source", rust::String(k.source));
    m->set_string("frame_id", rust::String(k.frame));
    m->set_string("validity", "ok");
    return m;
}
Array bytes(const uint8_t *p, size_t n) {
    arrow::UInt8Builder b;
    check(b.AppendValues(p, n));
    return unwrap(b.Finish());
}
Array encode(const Cloud &c) {
    arrow::LargeBinaryBuilder b;
    arrow::UInt32Builder w, h;
    check(b.Append(c.points.data(), c.points.size()));
    check(w.Append(c.width));
    check(h.Append(c.height));
    return unwrap(
        arrow::StructArray::Make({unwrap(b.Finish()), unwrap(w.Finish()), unwrap(h.Finish())},
                                 std::vector<std::string>{"points", "width", "height"}));
}
Cloud decode(const arrow::Array &a, size_t limit) {
    ensure(a.type_id() == arrow::Type::STRUCT && a.length() == 1 && !a.IsNull(0),
           "expected one valid Struct");
    auto &s = static_cast<const arrow::StructArray &>(a);
    ensure(s.num_fields() == 3, "expected points,width,height");
    auto p = s.GetFieldByName("points"), w = s.GetFieldByName("width"),
         h = s.GetFieldByName("height");
    ensure(p && w && h && p->type_id() == arrow::Type::LARGE_BINARY &&
               w->type_id() == arrow::Type::UINT32 && h->type_id() == arrow::Type::UINT32 &&
               !p->IsNull(0) && !w->IsNull(0) && !h->IsNull(0),
           "invalid cloud fields");
    auto view = static_cast<arrow::LargeBinaryArray &>(*p).GetView(0);
    Cloud c{static_cast<arrow::UInt32Array &>(*w).Value(0),
            static_cast<arrow::UInt32Array &>(*h).Value(0),
            {}};
    ensure(view.size() % 16 == 0 && uint64_t(c.width) * c.height == view.size() / 16,
           "bad XYZI length");
    ensure(view.size() <= limit, "queue_bytes");
    if (!view.empty())
        c.points.assign(view.begin(), view.end());
    return c;
}
void accept(Queue &q, const Input &in, Ns arrival) {
    q.poll(arrival);
    const auto limit = q.available();
    auto &m = *in.meta;
    const auto port = in.port == "cloud"        ? Port::Cloud
                      : in.port == "point_time" ? Port::PointTime
                                                : Port::Imu;
    const bool imu = port == Port::Imu;
    Key k;
    k.seq = -1;
    std::optional<Cloud> c;
    std::optional<Times> times;
    Vec rate{};
    std::string code = "bad_header";
    try {
        k.stamp = m.get_int("stamp_ns");
        k.seq = m.get_int("header_seq");
        k.source = std::string(m.get_str("source"));
        k.frame = std::string(m.get_str("frame_id"));
        ensure(k.stamp > 0 && k.seq >= 0 && valid_name(k.frame) && !k.source.empty() &&
                   k.source.size() <= 256,
               "invalid header");
        auto status = std::string(m.get_str("validity"));
        bool reason = false;
        for (auto &key : m.list_keys()) {
            auto name = std::string(key);
            reason |= name == "reason";
            if (!imu && (name == "distortion_version" || name == "distortion_reference")) {
                code = "already_corrected";
                throw std::invalid_argument(name);
            }
        }
        if (status != "ok") {
            code = "invalid_quality";
            throw std::invalid_argument(status +
                                        (reason ? " " + std::string(m.get_str("reason")) : ""));
        }
        auto &a = *in.data;
        code = "bad_" + in.port;
        ensure(a.ValidateFull().ok() && !a.null_count(), "invalid Arrow data or null");
        if (in.port == "cloud")
            c = decode(a, limit);
        else if (in.port == "point_time") {
            ensure(m.get_int("point_time_version") == 1, "expected point_time_version=1");
            ensure(a.type_id() == arrow::Type::INT64, "expected Int64");
            ensure(uint64_t(a.length()) <= limit / sizeof(Ns), "queue_bytes");
            times.emplace(a.length());
            if (a.length())
                std::memcpy(times->data(), static_cast<const arrow::Int64Array &>(a).raw_values(),
                            a.length() * 8);
        } else {
            ensure(imu && a.type_id() == arrow::Type::UINT8 && a.length() == 48,
                   "expected UInt8[48]");
            static_assert(sizeof(double) == 8);
            auto p = static_cast<const arrow::UInt8Array &>(a).raw_values();
            for (int i = 0; i < 3; ++i) {
                auto u = p + i * 8;
                uint64_t bits = 0;
                for (int j = 7; j >= 0; --j)
                    bits = (bits << 8) | u[j];
                std::memcpy(&rate[i], &bits, 8);
            }
        }
    } catch (const std::exception &e) {
        if (k.source.size() > 256)
            k.source.clear();
        // An invalid identifier cannot safely address a pending or decided key.
        if (!valid_name(k.frame))
            k.frame.clear();
        if (code != "invalid_quality" && std::string(e.what()) == "queue_bytes")
            code = "queue_bytes";
        return q.reject(k, port, code, e.what(), arrival);
    }
    // Keep delivery outside the decoding catch. A failed send is fatal.
    if (imu)
        q.sample(k, rate, arrival);
    else
        q.push(k, std::move(c), std::move(times), arrival);
}
} // namespace distortion
