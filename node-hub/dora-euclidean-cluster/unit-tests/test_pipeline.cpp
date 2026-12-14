#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

#include "euclidean_cluster/pipeline.hpp"
#include "euclidean_cluster/pointcloud_codec.hpp"
#include "test_support.hpp"

#ifndef TEST_DATA_DIR
#error "TEST_DATA_DIR must point at the sample data directory"
#endif

namespace {

using euclidean_cluster::ClusterResult;
using euclidean_cluster::EuclideanClusterPipeline;
using euclidean_cluster::LidarRawObject;
using euclidean_cluster::PointCloudFrame;
using euclidean_cluster::PointXYZI;

bool loadSampleFrame(PointCloudFrame& frame) {
    std::ifstream file(std::string(TEST_DATA_DIR) + "/sample_frame.txt");
    if (!file) {
        return false;
    }
    std::string error;
    if (!euclidean_cluster::loadXyziText(file, 1735689600.0, "lidar", frame, error)) {
        std::fprintf(stderr, "sample_frame.txt: %s\n", error.c_str());
        return false;
    }
    return true;
}

const LidarRawObject* findObject(const ClusterResult& result, bool positive_x) {
    for (const LidarRawObject& object : result.objects) {
        if ((object.position.x > 0.0F) == positive_x) {
            return &object;
        }
    }
    return nullptr;
}

void testSampleFrame() {
    PointCloudFrame frame;
    CHECK(loadSampleFrame(frame));
    CHECK(frame.points.size() == 355);

    const EuclideanClusterPipeline pipeline;
    const ClusterResult result = pipeline.process(frame.points);

    CHECK(result.cluster_count == 2);
    CHECK(result.objects.size() == 2);
    CHECK(result.clustered_points.size() == 352);

    const LidarRawObject* left = findObject(result, true);
    CHECK(left != nullptr);
    if (left != nullptr) {
        CHECK_NEAR(left->lwh.x, 2.0, 0.15);
        CHECK_NEAR(left->lwh.y, 1.0, 0.15);
        CHECK_NEAR(left->lwh.z, 0.4, 0.02);
        CHECK_NEAR(left->position.x, 8.0, 0.2);
        CHECK_NEAR(left->position.y, 2.0, 0.2);
    }

    const LidarRawObject* right = findObject(result, false);
    CHECK(right != nullptr);
    if (right != nullptr) {
        CHECK_NEAR(right->lwh.x, 1.0, 0.15);
        CHECK_NEAR(right->lwh.y, 1.0, 0.15);
        CHECK_NEAR(right->position.x, -6.0, 0.2);
        CHECK_NEAR(right->position.y, -3.0, 0.2);
    }

    for (const PointXYZI& point : result.clustered_points) {
        CHECK(point.intensity >= 0.0F);
        CHECK(point.intensity < static_cast<float>(result.cluster_count));
    }
}

void testFootprintFilter() {
    std::vector<PointXYZI> cloud;
    for (int i = 0; i <= 100; ++i) {
        for (int j = 0; j <= 40; ++j) {
            const bool perimeter = (i == 0 || i == 100 || j == 0 || j == 40);
            cloud.push_back(PointXYZI{static_cast<float>(i) * 0.1F,
                                      static_cast<float>(j) * 0.1F,
                                      perimeter ? 0.1F : 0.5F, 0.0F});
        }
    }

    const EuclideanClusterPipeline pipeline;
    const ClusterResult result = pipeline.process(cloud);
    CHECK(result.cluster_count >= 1);
    CHECK(result.objects.empty());
    // 目标被面积过滤，但点云仍然输出；近原点处栅格分辨率较粗，允许少量点单独成簇。
    CHECK(result.clustered_points.size() >= cloud.size() * 9 / 10);
}

void testSmallClustersDropped() {
    // 原始实现固定丢弃少于 11 点的簇。
    std::vector<PointXYZI> cloud;
    for (int i = 0; i < 10; ++i) {
        cloud.push_back(PointXYZI{5.0F, 0.0F, 0.2F, 0.0F});
    }

    const EuclideanClusterPipeline pipeline;
    const ClusterResult result = pipeline.process(cloud);
    CHECK(result.cluster_count == 0);
    CHECK(result.objects.empty());
    CHECK(result.clustered_points.empty());
}

void testEmptyCloud() {
    const EuclideanClusterPipeline pipeline;
    const ClusterResult result = pipeline.process({});
    CHECK(result.cluster_count == 0);
    CHECK(result.objects.empty());
    CHECK(result.clustered_points.empty());
}

}  // namespace

int main() {
    testSampleFrame();
    testFootprintFilter();
    testSmallClustersDropped();
    testEmptyCloud();
    return test_support::finish("test_pipeline");
}
