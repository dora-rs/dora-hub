#include "stream.hpp"
#include <iostream>

int main() {
    Key k{"lidar", "laser", t0, 1};
    Config cfg{"laser", "imu"};
    for (bool last_imu : {false, true}) {
        Script s;
        s.input({"cloud", header(k), encode(point())});
        s.input(last_imu ? time_input(k) : gyro(t0));
        s.add(Kind::Stop);
        s.add(Kind::InputClosed);
        s.input(last_imu ? gyro(t0) : time_input(k));
        s.add(Kind::AllInputsClosed);
        Capture out;
        run_node(s.stream(), cfg, out.sink());
        std::cout << "clouds=" << out.clouds.size() << " unread=" << s.events.size() << std::endl;
        CHECK(s.events.empty() && out.clouds.size() == 1);
        near(out.clouds.front(), {10, 0, 0});
        CHECK(out.diag.size() == 2 && out.diag[0].at("code") == "ok");
        CHECK(out.diag[1].at("code") == "summary" && out.diag[1].at("success") == 1);
    }

    for (bool stop : {false, true}) {
        Script s;
        s.input({"cloud", header(k), encode(point())});
        if (stop)
            s.add(Kind::Stop);
        s.add(Kind::AllInputsClosed);
        Capture out;
        run_node(s.stream(), cfg, out.sink());
        CHECK(out.clouds.empty() && out.diag.size() == 2);
        CHECK(out.diag[0].at("code") == "missing_point_time" && out.diag[0].at("timeout") == false);
        CHECK(out.diag[1].at("code") == "summary" && out.diag[1].at("rejected") == 1);
    }
    // A Stop must not extend a frame's original deadline.
    {
        Script s;
        s.input({"cloud", header(k), encode(point())});
        s.add(Kind::Stop, 100 * ms);
        s.input(time_input(k), 100 * ms);
        s.add(Kind::AllInputsClosed);
        Capture out;
        run_node(s.stream(), cfg, out.sink());
        CHECK(out.clouds.empty() && out.diag.size() == 3);
        CHECK(out.diag[0].at("timeout") == true && out.diag[0].at("wait_ns") == cfg.wait);
        CHECK(out.diag[1].at("code") == "late_or_duplicate");
        CHECK(out.diag[2].at("code") == "summary");
    }
    // Repeated Stop, partial closure and idle polls cannot restart the budget.
    {
        Script s;
        s.input({"cloud", header(k), encode(point())});
        s.add(Kind::Stop);
        s.add(Kind::Empty);
        s.add(Kind::Timeout);
        s.add(Kind::InputClosed);
        s.add(Kind::Stop, 100 * ms + ms / 2);
        auto stream = s.stream();
        auto read = stream.read;
        size_t polls = 0;
        stream.read = [&](uint64_t wait) {
            CHECK(++polls < 15);
            if (s.tick >= 2 * ms)
                CHECK(Ns(wait) * ms <= 252 * ms - s.tick);
            return read(wait);
        };
        Capture out;
        auto slow = cfg;
        slow.wait = 500 * ms;
        bool expired = false;
        try {
            run_node(stream, slow, out.sink());
        } catch (const DrainTimeout &) {
            expired = true;
        }
        CHECK(expired && s.tick == 252 * ms && out.clouds.empty());
        CHECK(out.diag.size() == 1 && out.diag[0].at("code") == "drain_timeout");
        CHECK(out.diag[0].at("pending") == 1 && out.diag[0].at("timeouts") == 0);
    }
    {
        Script s;
        s.add(Kind::Stop);
        s.add(Kind::Error);
        s.add(Kind::AllInputsClosed);
        Capture out;
        fails([&] { run_node(s.stream(), cfg, out.sink()); });
        CHECK(out.diag.empty() && s.events.size() == 1);
    }
    for (bool fail_cloud : {true, false}) {
        Script s;
        s.add(Kind::Stop);
        s.input({"cloud", header(k), encode(point())});
        s.input(time_input(k));
        s.input(gyro(t0));
        s.add(Kind::AllInputsClosed);
        int sends = 0;
        fails([&] {
            run_node(s.stream(), cfg, [&](std::string port, const Array &, Meta) {
                ++sends;
                if ((port == "cloud") == fail_cloud)
                    throw std::runtime_error("send failed");
            });
        });
        CHECK(sends == (fail_cloud ? 1 : 2) && s.events.size() == 1);
    }

    // A rounded millisecond wait may deliver another key just after expiry.
    // The expired frame must be rejected without losing the event already read.
    {
        Script s;
        auto other = k;
        ++other.seq;
        s.input({"cloud", header(k), encode(point())});
        s.add(Kind::Stop, ms / 2);
        s.input({"cloud", header(other), encode(point(11))}, 200 * ms);
        s.input(time_input(other));
        s.input(gyro(t0));
        s.add(Kind::AllInputsClosed);
        Capture out;
        run_node(s.stream(), cfg, out.sink());
        CHECK(out.clouds.size() == 1 && out.diag.size() == 3);
        near(out.clouds.front(), {11, 0, 0});
        CHECK(out.diag[0].at("code") == "missing_point_time" && out.diag[0].at("timeout") == true);
        CHECK(out.diag[1].at("header_seq") == other.seq && out.diag[2].at("code") == "summary");
    }
}
