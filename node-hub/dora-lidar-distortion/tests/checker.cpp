#include "stream.hpp"
#include "scenario.hpp"
#include <cstdlib>
#include <cstring>

namespace {
Input diag(int seq, bool summary) {
    auto m = header({"dora-lidar-distortion", "none", t0, seq});
    m->set_int("version", 1);
    Json j = {{"version", 1},
              {"code", summary ? "summary" : "ok"},
              {"source", "scan"},
              {"frame_id", "rslidar"},
              {"stamp_ns", example::epoch},
              {"header_seq", 0},
              {"imu_left_ns", example::epoch},
              {"imu_right_ns", example::epoch + 100 * ms},
              {"invalid_xyz", 0},
              {"success", 1},
              {"rejected", 0},
              {"timeouts", 0},
              {"pending", 0}};
    auto str = j.dump();
    return {"diag", std::move(m), bytes(reinterpret_cast<const uint8_t *>(str.data()), str.size())};
}
Input cloud() {
    auto m = header({"dora-lidar-distortion", "rslidar", example::epoch, 0});
    m->set_int("distortion_version", 1);
    m->set_string("distortion_reference", "start");
    m->set_string("original_source", "scan");
    m->set_int("original_header_seq", 0);
    m->set_string("imu_source", "gyro");
    Cloud c{2, 2, {}};
    for (int i = 0; i < 4; ++i) {
        auto p = example::wall(i, 4);
        float v[]{float(p.x), float(p.y), float(p.z), float(i)};
        auto b = reinterpret_cast<uint8_t *>(v);
        c.points.insert(c.points.end(), b, b + 16);
    }
    return {"cloud", std::move(m), encode(c)};
}
} // namespace
int main() {
    unsetenv("DISTORTION_EVIDENCE_DIR");
    example::Scenario fixture("dataflow");
    fixture.total = 1;
    fixture.n = 4;
    Script s;
    s.input(diag(0, false));
    s.add(Kind::Stop);
    s.input(diag(1, true));
    s.input(cloud());
    s.add(Kind::AllInputsClosed);
    example::check(s.stream(), fixture);
    CHECK(s.events.empty());

    // A legitimate cloud can still be queued on a different port after summary.
    Script tail;
    tail.input(diag(0, false));
    tail.input(diag(1, true));
    tail.add(Kind::Stop);
    tail.add(Kind::Empty);
    tail.add(Kind::InputClosed);
    tail.input(cloud());
    tail.add(Kind::AllInputsClosed);
    example::check(tail.stream(), fixture);
    CHECK(tail.events.empty());
    for (int mode = 0; mode < 5; ++mode) {
        Script bad;
        bad.input(diag(0, false));
        if (mode != 0)
            bad.input(diag(1, true));
        bad.add(Kind::Stop);
        if (mode != 1)
            bad.input(cloud());
        if (mode == 2)
            bad.input(cloud());
        if (mode == 3)
            bad.input(diag(2, true));
        if (mode != 4)
            bad.add(Kind::AllInputsClosed);
        fails([&] { example::check(bad.stream(), fixture); });
        if (mode == 4)
            CHECK(bad.tick == 253 * ms);
    }
    Script mismatch;
    mismatch.input(diag(0, false));
    mismatch.input(cloud());
    mismatch.add(Kind::Stop);
    mismatch.input(diag(1, true));
    mismatch.add(Kind::AllInputsClosed);
    fixture.total = 2;
    fails([&] { example::check(mismatch.stream(), fixture); });
}
