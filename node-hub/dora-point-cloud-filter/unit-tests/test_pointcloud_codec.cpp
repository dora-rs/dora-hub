#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

#include "point_cloud_filter/pointcloud_codec.hpp"
#include "test_support.hpp"

using point_cloud_filter::PointCloudFrame;
using point_cloud_filter::PointXYZI;

namespace {

void testBinaryRoundTrip() {
    PointCloudFrame frame;
    frame.header.timestamp = 1735689600.25;
    frame.points = {
        PointXYZI{1.0F, 2.0F, 3.0F, 4.0F},
        PointXYZI{-1.5F, -2.5F, -3.5F, 0.5F},
    };

    const std::vector<char> encoded = point_cloud_filter::encodeXyzi(frame);
    CHECK(encoded.size() == point_cloud_filter::kPointCloudHeaderSize +
                               2 * point_cloud_filter::kPointCloudPointSize);

    PointCloudFrame decoded;
    CHECK(point_cloud_filter::decodeXyzi(encoded.data(), encoded.size(), decoded));
    CHECK(decoded.points.size() == 2);
    CHECK(decoded.header.timestamp == frame.header.timestamp);
    CHECK(decoded.points[0].x == 1.0F);
    CHECK(decoded.points[0].intensity == 4.0F);
    CHECK(decoded.points[1].z == -3.5F);
}

void testBinaryRejectsBadLength() {
    PointCloudFrame frame;
    frame.header.timestamp = 1.0;
    frame.points = {PointXYZI{1.0F, 1.0F, 1.0F, 0.0F}};
    const std::vector<char> encoded = point_cloud_filter::encodeXyzi(frame);

    PointCloudFrame decoded;
    CHECK(!point_cloud_filter::decodeXyzi(encoded.data(), encoded.size() - 4, decoded));
    CHECK(!point_cloud_filter::decodeXyzi(encoded.data(), 4, decoded));
    CHECK(!point_cloud_filter::decodeXyzi(nullptr, 0, decoded));
}

void testTextCloud() {
    std::istringstream input(
        "# comment\n"
        "1.0 2.0 3.0 0.5\n"
        "\n"
        "4.0 5.0 6.0\n");
    PointCloudFrame frame;
    std::string error;
    CHECK(point_cloud_filter::loadXyziText(input, 10.0, "lidar", frame, error));
    CHECK(frame.points.size() == 2);
    CHECK(frame.points[0].intensity == 0.5F);
    CHECK(frame.points[1].intensity == 0.0F);
    CHECK(frame.header.timestamp == 10.0);
}

void testPcdAscii() {
    std::istringstream input(
        "# .PCD v0.7\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        "WIDTH 2\n"
        "HEIGHT 1\n"
        "POINTS 2\n"
        "DATA ascii\n"
        "1.0 2.0 3.0 100\n"
        "4.0 5.0 6.0 200\n");
    PointCloudFrame frame;
    std::string error;
    CHECK(point_cloud_filter::loadPcd(input, 0.0, "lidar", frame, error));
    CHECK(frame.points.size() == 2);
    CHECK(frame.points[1].x == 4.0F);
    CHECK(frame.points[1].intensity == 200.0F);
}

void testPcdRejectsUnsupportedLayout() {
    std::istringstream input(
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 8\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        "POINTS 1\n"
        "DATA ascii\n"
        "1.0 2.0 3.0\n");
    PointCloudFrame frame;
    std::string error;
    CHECK(!point_cloud_filter::loadPcd(input, 0.0, "lidar", frame, error));
    CHECK(!error.empty());
}

}  // namespace

int main() {
    testBinaryRoundTrip();
    testBinaryRejectsBadLength();
    testTextCloud();
    testPcdAscii();
    testPcdRejectsUnsupportedLayout();
    return test_support::finish("test_pointcloud_codec");
}
