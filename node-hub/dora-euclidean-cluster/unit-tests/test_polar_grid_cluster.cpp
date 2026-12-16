#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "euclidean_cluster/polar_grid_cluster.hpp"
#include "test_support.hpp"

namespace {

using euclidean_cluster::PointXYZI;

void addBlob(std::vector<PointXYZI>& cloud, float x, float y, float z, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        cloud.push_back(PointXYZI{x, y, z, 0.0F});
    }
}

bool rejectsConfig(const euclidean_cluster::PolarGridConfig& config) {
    try {
        const euclidean_cluster::PolarGridClusterer clusterer(config);
        (void)clusterer;
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

void testTwoSeparatedBlobs() {
    std::vector<PointXYZI> cloud;
    addBlob(cloud, 5.0F, 0.0F, 0.2F, 30);
    addBlob(cloud, -5.0F, 3.0F, 0.2F, 40);

    const euclidean_cluster::PolarGridClusterer clusterer;
    const auto clusters = clusterer.cluster(cloud);
    CHECK(clusters.size() == 2);
    CHECK(clusters[0].size() == 30);
    CHECK(clusters[1].size() == 40);
}

void testMinClusterPoints() {
    std::vector<PointXYZI> cloud;
    addBlob(cloud, 20.0F, 0.0F, 0.2F, 10);
    addBlob(cloud, 20.0F, 5.0F, 0.2F, 11);

    const euclidean_cluster::PolarGridClusterer clusterer;
    const auto clusters = clusterer.cluster(cloud);
    CHECK(clusters.size() == 1);
    CHECK(clusters[0].size() == 11);
}

void testHeightAndRangeFiltering() {
    std::vector<PointXYZI> cloud;
    addBlob(cloud, 0.0F, 8.0F, 1.5F, 30);   // 高于 max_z_height
    addBlob(cloud, 60.0F, 0.0F, 0.2F, 30);  // 超出 max_range
    addBlob(cloud, 10.0F, 0.0F, 0.2F, 30);  // 有效
    cloud.push_back(PointXYZI{std::nan(""), 0.0F, 0.0F, 0.0F});

    const euclidean_cluster::PolarGridClusterer clusterer;
    const auto clusters = clusterer.cluster(cloud);
    CHECK(clusters.size() == 1);
    CHECK(clusters[0].size() == 30);
}

void testAngleWrapAround() {
    // 方位角 0.1° 与 359.9° 在栅格上首尾相接，应归为同一簇。
    const float small_angle = 0.1F / 180.0F * 3.14159265358979323846F;
    const float large_angle = 359.9F / 180.0F * 3.14159265358979323846F;
    std::vector<PointXYZI> cloud;
    for (int i = 0; i < 6; ++i) {
        cloud.push_back(PointXYZI{10.0F * std::cos(small_angle), 10.0F * std::sin(small_angle),
                                  0.2F, 0.0F});
        cloud.push_back(PointXYZI{10.0F * std::cos(large_angle), 10.0F * std::sin(large_angle),
                                  0.2F, 0.0F});
    }

    const euclidean_cluster::PolarGridClusterer clusterer;
    const auto clusters = clusterer.cluster(cloud);
    CHECK(clusters.size() == 1);
    CHECK(clusters[0].size() == 12);
}

void testCustomConfig() {
    // 与原始构造函数一致：max_z_height 可配置。
    euclidean_cluster::PolarGridConfig config;
    config.max_z_height = 2.0F;
    std::vector<PointXYZI> cloud;
    addBlob(cloud, 0.0F, 8.0F, 1.5F, 30);
    addBlob(cloud, 8.0F, 0.0F, 0.2F, 5);

    const euclidean_cluster::PolarGridClusterer clusterer(config);
    const auto clusters = clusterer.cluster(cloud);
    CHECK(clusters.size() == 1);
    CHECK(clusters[0].size() == 30);
}

void testConfigurablePointCounts() {
    // 默认 11 点来自原始实现；最小/最大点数可配置，且不影响其他计算。
    std::vector<PointXYZI> cloud;
    addBlob(cloud, 10.0F, 0.0F, 0.2F, 25);
    addBlob(cloud, 20.0F, 0.0F, 0.2F, 11);

    euclidean_cluster::PolarGridConfig config;
    config.min_cluster_points = 12;
    {
        const euclidean_cluster::PolarGridClusterer clusterer(config);
        const auto clusters = clusterer.cluster(cloud);
        CHECK(clusters.size() == 1);
        CHECK(clusters[0].size() == 25);
    }

    config.min_cluster_points = 5;
    config.max_cluster_points = 20;
    {
        const euclidean_cluster::PolarGridClusterer clusterer(config);
        const auto clusters = clusterer.cluster(cloud);
        CHECK(clusters.size() == 1);
        CHECK(clusters[0].size() == 11);
    }
}

void testZeroRangeBinsRejected() {
    // max_range=1、polar_range_size=2 会算出 0 个径向 bin；此前射程内的点会被索引成 -1。
    euclidean_cluster::PolarGridConfig config;
    config.max_range = 1.0F;
    config.polar_range_size = 2.0F;
    CHECK(rejectsConfig(config));
}

void testZeroAngleSegmentsRejected() {
    // 角度步长 720° 超过一个整圆，会算出 0 个角度分段。
    euclidean_cluster::PolarGridConfig config;
    config.polar_angle_deg = 720.0F;
    CHECK(rejectsConfig(config));
}

void testEmptyCloud() {
    const euclidean_cluster::PolarGridClusterer clusterer;
    const std::vector<PointXYZI> cloud;
    CHECK(clusterer.cluster(cloud).empty());
}

}  // namespace

int main() {
    testTwoSeparatedBlobs();
    testMinClusterPoints();
    testHeightAndRangeFiltering();
    testAngleWrapAround();
    testCustomConfig();
    testConfigurablePointCounts();
    testZeroRangeBinsRejected();
    testZeroAngleSegmentsRejected();
    testEmptyCloud();
    return test_support::finish("test_polar_grid_cluster");
}
