// 单帧只有一个 elevation 样本时，A-GLE 不能把传感器高度归零。
//
// calc_mean_stdev 在样本数 ≤ 1 时不写 mean/stdev，调用方原先会把 elevation_thr_[0]
// 置 0、sensor_height_ 置 0，于是下一帧同样的点被判成非地面（评审给出的复现点：
// x ≈ 4 m 的单块平地 patch，第一帧 36 地面 / 第二帧 36 非地面）。
// 现在样本不足时保留上一次的标定，同一帧重复输入必须给出一致结果。
#include <cstddef>

#include "patchworkpp/patchworkpp.hpp"
#include "test_support.hpp"

namespace {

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

    const pcl::PointCloud<pcl::PointXYZI> cloud = makePatch(4.0F);
    pcl::PointCloud<pcl::PointXYZI> first_ground;
    pcl::PointCloud<pcl::PointXYZI> first_nonground;
    pcl::PointCloud<pcl::PointXYZI> second_ground;
    pcl::PointCloud<pcl::PointXYZI> second_nonground;
    double time_taken = 0.0;

    patchwork.estimate_ground(cloud, first_ground, first_nonground, time_taken);
    patchwork.estimate_ground(cloud, second_ground, second_nonground, time_taken);

    CHECK(first_ground.size() + first_nonground.size() == cloud.size());
    CHECK(second_ground.size() + second_nonground.size() == cloud.size());
    // 同一帧重复输入：两次结果必须一致，且都被判为地面。
    CHECK(first_ground.size() == second_ground.size());
    CHECK(first_ground.size() == 36);
    CHECK(second_ground.size() == 36);
    CHECK(first_nonground.empty());
    CHECK(second_nonground.empty());

    return test_support::finish("test_single_patch_calibration");
}
