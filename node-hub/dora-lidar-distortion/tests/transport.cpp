#include "check.hpp"
#include "transport.hpp"
#include <arrow/c/bridge.h>
#include <cstdlib>
#include <iostream>

int main() {
    setenv("LIDAR_FRAME", "laser", 1);
    setenv("IMU_FRAME", "imu", 1);
    for (auto v : {"0,0,0,0", "1,1,1,1", "nan,0,0,1", "0,0,0,1,", "0,0,1"}) {
        setenv("Q_LIDAR_FROM_IMU_XYZW", v, 1);
        fails(settings);
    }
    setenv("Q_LIDAR_FROM_IMU_XYZW", "0,0,0,1", 1);
    for (auto v : {"0", "-1", "200x", "60001", "9223372036854775808"}) {
        setenv("WAIT_MS", v, 1);
        fails(settings);
    }
    unsetenv("WAIT_MS");
    auto cfg = settings();
    Json config = {{"inputs", {{"cloud", 1}, {"imu", 1}}}, {"outputs", {"cloud", "diag"}}};
    fails([&] { wiring(config); });
    config["inputs"]["point_time"] = 1;
    wiring(config);
    fails([] { checked(DoraResult{rust::String("forced failure")}); });
    auto a = encode(point());
    auto both = arrow::Concatenate({encode(Cloud{}), a}).ValueOrDie();
    auto sliced = both->Slice(1);
    ArrowArray data{};
    ArrowSchema schema{};
    CHECK(arrow::ExportArray(*sliced, &data, &schema).ok());
    sliced.reset();
    both.reset();
    auto imported = arrow::ImportArray(&data, &schema).ValueOrDie();
    CHECK(!data.release && !schema.release);
    auto c = decode(*imported, 16);
    imported.reset();
    near(c, {10, 0, 0});
    fails([&] { decode(*a, 15); });
    fails([&] { decode(*a->Slice(0, 0), 16); });
    fails([&] { decode(*arrow::MakeArrayOfNull(a->type(), 1).ValueOrDie(), 16); });
    fails([&] { decode(*encode({UINT32_MAX, UINT32_MAX, {}}), 16); });
    fails([&] { decode(*encode({1, 1, {1, 2}}), 16); });
    CHECK(decode(*encode(Cloud{}), 16).points.empty());
    std::vector<Result> events;
    Queue q(cfg, [&](Result r) { events.push_back(std::move(r)); });
    Key k{"lidar", "laser", t0, 0};
    auto expect = [&](std::string code) { CHECK(!events.empty() && events.back().code == code); };
    auto bad = [&](std::string code, auto change) {
        ++k.seq;
        Input in{"cloud", header(k), a};
        change(in);
        auto before = events.size();
        accept(q, in, 0);
        CHECK(events.size() == before + 1 && !events.back().cloud);
        expect(code);
    };
    bad("bad_header", [](Input &in) { in.meta->set_int("stamp_ns", 0); });
    bad("bad_header", [](Input &in) { in.meta->set_string("header_seq", "1"); });
    bad("invalid_quality", [](Input &in) {
        in.meta->set_string("validity", "degraded");
        in.meta->set_string("reason", "clock");
    });
    CHECK(events.back().reason.find("clock") != std::string::npos);
    bad("already_corrected", [](Input &in) { in.meta->set_int("distortion_version", 1); });
    bad("bad_cloud", [](Input &in) { in.data = in.data->Slice(1); });
    bad("bad_point_time", [](Input &in) { in.port = "point_time"; });
    bad("bad_point_time", [](Input &in) {
        in.port = "point_time";
        in.meta->set_int("point_time_version", 2);
    });
    bad("bad_point_time", [](Input &in) {
        in.port = "point_time";
        in.meta->set_int("point_time_version", 1);
    });
    bad("bad_point_time", [](Input &in) {
        in.port = "point_time";
        in.meta->set_int("point_time_version", 1);
        in.data = arrow::MakeArrayOfNull(arrow::int64(), 1).ValueOrDie();
    });
    bad("bad_point_time", [](Input &in) {
        in.port = "point_time";
        in.meta->set_string("point_time_version", "1");
    });
    bad("bad_imu", [](Input &in) { in.port = "imu"; });
    ++k.seq;
    auto im = header({"gyro", "imu", t0, 0});
    im->set_string("validity", "bad");
    im->set_string("reason", "saturated");
    uint8_t payload[48]{};
    accept(q, {"imu", std::move(im), bytes(payload, 48)}, 0);
    expect("invalid_quality");
    CHECK(q.count() == 0);
    auto cloud_meta = header(k);
    accept(q, {"cloud", std::move(cloud_meta), a}, 0);
    auto wrong = header(k);
    wrong->set_int("point_time_version", 1);
    accept(q, {"point_time", std::move(wrong), a}, 0);
    expect("bad_point_time");
    CHECK(q.pending() == 0);
    accept(q, {"cloud", header(k), a}, 0);
    expect("late_or_duplicate");
    ++k.seq;
    arrow::Int64Builder b;
    CHECK(b.Append(-1).ok());
    CHECK(b.Append(0).ok());
    auto m = header(k);
    m->set_int("point_time_version", 1);
    accept(q, {"point_time", std::move(m), b.Finish().ValueOrDie()->Slice(1)}, 0);
    uint8_t imu[49] = {255};
    accept(q, {"imu", header({"gyro", "imu", t0, 0}), bytes(imu, 49)->Slice(1)}, 0);
    accept(q, {"cloud", header(k), a}, 0);
    expect("ok");
    near(*events.back().cloud, {10, 0, 0});
    CHECK(events.back().key.seq == k.seq);
}
