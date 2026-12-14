#include <cmath>
#include <cstddef>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "euclidean_cluster/pointcloud_codec.hpp"
#include "test_support.hpp"

namespace {

using euclidean_cluster::PointCloudFrame;
using euclidean_cluster::PointXYZI;

PointCloudFrame makeFrame() {
    PointCloudFrame frame;
    frame.header.frame_id = "lidar";
    frame.header.timestamp = 1735689600.25;
    frame.points = {PointXYZI{1.0F, 2.0F, 3.0F, 4.0F},
                    PointXYZI{-1.5F, 0.5F, 0.25F, 0.75F},
                    PointXYZI{10.0F, -2.0F, 0.0F, 100.0F}};
    return frame;
}

void testRoundTrip() {
    const PointCloudFrame frame = makeFrame();
    const std::vector<char> encoded = euclidean_cluster::encodeXyzi(frame);
    CHECK(encoded.size() == euclidean_cluster::kPointCloudHeaderSize +
                                  3 * euclidean_cluster::kPointCloudPointSize);

    PointCloudFrame decoded;
    CHECK(euclidean_cluster::decodeXyzi(encoded.data(), encoded.size(), decoded));
    CHECK_NEAR(decoded.header.timestamp, frame.header.timestamp, 1e-9);
    CHECK(decoded.points.size() == frame.points.size());
    for (std::size_t i = 0; i < frame.points.size(); ++i) {
        CHECK(decoded.points[i].x == frame.points[i].x);
        CHECK(decoded.points[i].y == frame.points[i].y);
        CHECK(decoded.points[i].z == frame.points[i].z);
        CHECK(decoded.points[i].intensity == frame.points[i].intensity);
    }
}

void testEmptyFrame() {
    PointCloudFrame frame;
    frame.header.timestamp = 42.0;
    const std::vector<char> encoded = euclidean_cluster::encodeXyzi(frame);
    CHECK(encoded.size() == euclidean_cluster::kPointCloudHeaderSize);

    PointCloudFrame decoded;
    CHECK(euclidean_cluster::decodeXyzi(encoded.data(), encoded.size(), decoded));
    CHECK(decoded.header.timestamp == 42.0);
    CHECK(decoded.points.empty());
}

void testInvalidFrames() {
    const PointCloudFrame frame = makeFrame();
    const std::vector<char> encoded = euclidean_cluster::encodeXyzi(frame);
    PointCloudFrame decoded;

    CHECK(!euclidean_cluster::decodeXyzi(nullptr, 0, decoded));
    CHECK(!euclidean_cluster::decodeXyzi(encoded.data(),
                                         euclidean_cluster::kPointCloudHeaderSize - 1, decoded));
    CHECK(!euclidean_cluster::decodeXyzi(encoded.data(), encoded.size() - 1, decoded));
    CHECK(!euclidean_cluster::decodeXyzi(encoded.data(), encoded.size() + 16, decoded));

    std::vector<char> nan_timestamp = encoded;
    const double nan_value = std::nan("");
    std::memcpy(nan_timestamp.data(), &nan_value, sizeof(nan_value));
    CHECK(!euclidean_cluster::decodeXyzi(nan_timestamp.data(), nan_timestamp.size(), decoded));
}

void testTextLoader() {
    std::istringstream input(
        "# sample\n"
        "\n"
        "1.0 2.0 3.0\n"
        "4.0 5.0 6.0 0.5\n"
        "  -1.0\t-2.0  -3.0  1.0\r\n");

    PointCloudFrame frame;
    std::string error;
    CHECK(euclidean_cluster::loadXyziText(input, 7.5, "base_link", frame, error));
    CHECK(error.empty());
    CHECK(frame.header.frame_id == "base_link");
    CHECK(frame.header.timestamp == 7.5);
    CHECK(frame.points.size() == 3);
    CHECK(frame.points[0].intensity == 0.0F);
    CHECK(frame.points[1].intensity == 0.5F);
    CHECK_NEAR(frame.points[2].x, -1.0, 1e-6);

    std::istringstream short_line("1.0 2.0\n");
    PointCloudFrame invalid;
    std::string short_error;
    CHECK(!euclidean_cluster::loadXyziText(short_line, 0.0, "lidar", invalid, short_error));
    CHECK(!short_error.empty());

    std::istringstream bad_number("1.0 2.0 abc\n");
    PointCloudFrame bad;
    std::string bad_error;
    CHECK(!euclidean_cluster::loadXyziText(bad_number, 0.0, "lidar", bad, bad_error));
    CHECK(!bad_error.empty());
}

}  // namespace

int main() {
    testRoundTrip();
    testEmptyFrame();
    testInvalidFrames();
    testTextLoader();
    return test_support::finish("test_pointcloud_codec");
}
