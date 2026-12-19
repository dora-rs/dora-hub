#include "events.hpp"
#include <chrono>
#include <iostream>

namespace distortion {
namespace {
struct Reporter {
    const Output &output;
    const Stream &stream;
    Ns arrival = 0, cloud_seq = 0, diag_seq = 0, rejected = 0, timeouts = 0;
    std::map<std::string, Ns> counts;

    void report(const Queue &queue, Result r) {
        Ns processing = 0;
        auto &k = r.key;
        const auto imu = r.cloud && r.cloud->points.empty() ? "" : queue.imu_source();
        if (r.cloud) {
            auto m = header({"dora-lidar-distortion", k.frame, k.stamp, cloud_seq});
            m->set_int("distortion_version", 1);
            m->set_string("distortion_reference", "start");
            m->set_string("original_source", rust::String(k.source));
            m->set_int("original_header_seq", k.seq);
            m->set_string("imu_source", rust::String(imu));
            output("cloud", encode(*r.cloud), std::move(m));
            processing = stream.clock() - arrival;
            ++cloud_seq;
        } else if (r.code != "summary" && r.code != "periodic") {
            if (r.code != "drain_timeout" && r.code != "duplicate_input" &&
                r.code != "duplicate_imu" && r.code != "late_or_duplicate")
                ++rejected;
            if (r.timeout)
                ++timeouts;
            std::cerr << r.code << " source=" << k.source << " frame_id=" << k.frame
                      << " stamp_ns=" << k.stamp << " header_seq=" << k.seq << " " << r.reason
                      << std::endl;
        }
        ++counts[r.code];
        counts["imu_evicted"] = queue.evictions();
        Json j = {{"version", 1},
                  {"code", r.code},
                  {"reason", r.reason},
                  {"source", k.source},
                  {"frame_id", k.frame},
                  {"stamp_ns", k.stamp},
                  {"header_seq", k.seq},
                  {"imu_source", imu},
                  {"end_ns", r.end},
                  {"imu_left_ns", r.left},
                  {"imu_right_ns", r.right},
                  {"invalid_xyz", r.invalid},
                  {"success", cloud_seq},
                  {"rejected", rejected},
                  {"timeout", r.timeout},
                  {"timeouts", timeouts},
                  {"pending", queue.pending()},
                  {"samples", queue.count()},
                  {"bytes", queue.retained()},
                  {"counts", counts},
                  {"wait_ns", r.wait},
                  {"imu_wait_ns", r.imu_wait},
                  {"core_ns", r.core},
                  {"processing_ns", processing}};
        auto data = j.dump();
        auto stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
        auto m = header({"dora-lidar-distortion", "none", stamp, diag_seq++});
        m->set_int("version", 1);
        output("diag", bytes(reinterpret_cast<const uint8_t *>(data.data()), data.size()),
               std::move(m));
    }
};
} // namespace

void run_node(Stream stream, const Config &cfg, const Output &output) {
    Reporter reporter{output, stream};
    Queue queue(cfg, [&](Result r) { reporter.report(queue, std::move(r)); });
    Ns next = stream.clock() + cfg.period;
    try {
        while (true) {
            auto tick = stream.clock();
            stream.check_budget(tick);
            queue.poll(tick);
            if (tick >= next) {
                reporter.report(queue, {{}, "periodic"});
                next = tick + cfg.period;
            }
            auto event = stream.next(queue.deadline(next));
            reporter.arrival = event.arrival;
            queue.poll(event.arrival);
            if (event.kind == Kind::AllInputsClosed)
                break;
            switch (event.kind) {
            case Kind::Input:
                accept(queue, event.input.value(), event.arrival);
                break;
            case Kind::NodeRestarted:
            case Kind::Reload:
                queue.restart();
                break;
            case Kind::Timeout:
                break;
            default:
                throw std::runtime_error("Dora event stream failure " +
                                         std::to_string(int(event.kind)));
            }
        }
    } catch (const DrainTimeout &e) {
        reporter.report(queue, {{},
                                "drain_timeout",
                                std::string(e.what()) + "; pending frames abandoned=" +
                                    std::to_string(queue.pending())});
        throw;
    }
    queue.poll(stream.clock(), true);
    reporter.report(queue, {{}, "summary"});
}
} // namespace distortion
