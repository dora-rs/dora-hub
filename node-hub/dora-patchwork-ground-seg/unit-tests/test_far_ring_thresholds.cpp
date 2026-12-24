// 远距 patch 的地面判定不能越界访问 A-GLE 阈值表。
//
// elevation_thr_ / flatness_thr_ 只有 num_rings_of_interest_（默认 4）个元素，
// 而 CZM 的 concentric_idx 会一直增长到最外环；索引前必须先判 near 区。
// 本测试在 _GLIBCXX_ASSERTIONS 下编译，越界会直接 abort（评审给出的复现点：
// x ≈ 30 m 的 36 点 patch）。
#include <cstddef>

#include "patchworkpp/patchworkpp.hpp"
#include "test_support.hpp"

namespace {

// 评审给出的复现数据：n = 0…35，x = base + 0.04*(n%6)，y = 0.1 + 0.03*floor(n/6)，
// z = -1.72，intensity = 0.1。
pcl::PointCloud<pcl::PointXYZI> makePatch(float base_x) {
    pcl::PointCloud<pcl::PointXYZI> cloud;
    cloud.width = 36;
    cloud.height = 1;
    cloud.is_dense = true;
    cloud.points.reserve(36);
    for (int n = 0; n < 36; ++n) {
        pcl::PointXYZI point;
        point.x = base_x + 0.04F * static_cast<float>(n % 6);
        point.y = 0.1F + 0.03F * static_cast<float>(n / 6);
        point.z = -1.72F;
        point.intensity = 0.1F;
        cloud.points.push_back(point);
    }
    return cloud;
}

}  // namespace

int main() {
    PatchWorkpp<pcl::PointXYZI> patchwork;  // 默认参数（sensor_height = 1.723 等）

    pcl::PointCloud<pcl::PointXYZI> cloud = makePatch(30.0F);
    pcl::PointCloud<pcl::PointXYZI> ground;
    pcl::PointCloud<pcl::PointXYZI> nonground;
    double time_taken = 0.0;

    patchwork.estimate_ground(cloud, ground, nonground, time_taken);

    // 远区不做 elevation / flatness 判定（见 estimate_ground 的 near-zone 分支），
    // 平坦且直立的远距 patch 应整块判为地面。
    CHECK(ground.size() + nonground.size() == cloud.size());
    CHECK(ground.size() == 36);
    CHECK(nonground.empty());

    return test_support::finish("test_far_ring_thresholds");
}
