// dora 侧地面分割封装：把 dora 的 XYZI 点转成 PCL 点云，调用原始 Patchwork++ 核心，
// 再把结果转回 dora 点类型并记录核心调用耗时。核心算法在 include/patchworkpp 中，
// 本文件不改动任何分割逻辑。
#include "ground_segmentation/ground_segmenter.hpp"

#include <chrono>
#include <cstddef>
#include <vector>

#include "patchworkpp/patchworkpp.hpp"

namespace ground_segmentation {

struct GroundSegmenter::Impl {
    Impl() : patchwork() {}

    PatchWorkpp<pcl::PointXYZI> patchwork;
};

namespace {

pcl::PointCloud<pcl::PointXYZI> toPcl(const PointCloud &points) {
    pcl::PointCloud<pcl::PointXYZI> cloud;
    cloud.is_dense = true;
    cloud.width = static_cast<std::uint32_t>(points.size());
    cloud.height = 1;
    cloud.points.reserve(points.size());
    for (const PointXYZI &point : points) {
        pcl::PointXYZI pcl_point;
        pcl_point.x = point.x;
        pcl_point.y = point.y;
        pcl_point.z = point.z;
        pcl_point.intensity = point.intensity;
        cloud.points.push_back(pcl_point);
    }
    return cloud;
}

PointCloud fromPcl(const pcl::PointCloud<pcl::PointXYZI> &cloud) {
    PointCloud points;
    points.reserve(cloud.size());
    for (const pcl::PointXYZI &pcl_point : cloud.points) {
        PointXYZI point;
        point.x = pcl_point.x;
        point.y = pcl_point.y;
        point.z = pcl_point.z;
        point.intensity = pcl_point.intensity;
        points.push_back(point);
    }
    return points;
}

}  // namespace

GroundSegmenter::GroundSegmenter(const SegmenterConfig &config)
    : config_(config), impl_(new Impl()) {
    PatchWorkpp<pcl::PointXYZI>::Config core_config;
    core_config.verbose = config.verbose;
    core_config.sensor_height = config.sensor_height;
    core_config.num_iter = config.num_iter;
    core_config.num_lpr = config.num_lpr;
    core_config.num_min_pts = config.num_min_pts;
    core_config.th_seeds = config.th_seeds;
    core_config.th_dist = config.th_dist;
    core_config.th_seeds_v = config.th_seeds_v;
    core_config.th_dist_v = config.th_dist_v;
    core_config.uprightness_thr = config.uprightness_thr;
    core_config.adaptive_seed_selection_margin = config.adaptive_seed_selection_margin;
    core_config.RNR_ver_angle_thr = config.RNR_ver_angle_thr;
    core_config.RNR_intensity_thr = config.RNR_intensity_thr;
    core_config.enable_RNR = config.enable_RNR;
    core_config.enable_RVPF = config.enable_RVPF;
    core_config.enable_TGR = config.enable_TGR;
    impl_->patchwork.configure(core_config);
}

GroundSegmenter::~GroundSegmenter() = default;

SegmentationResult GroundSegmenter::process(const PointCloudFrame &frame) {
    const pcl::PointCloud<pcl::PointXYZI> cloud_in = toPcl(frame.points);

    pcl::PointCloud<pcl::PointXYZI> cloud_ground;
    pcl::PointCloud<pcl::PointXYZI> cloud_nonground;
    double time_taken = 0.0;

    const auto begin = std::chrono::steady_clock::now();
    impl_->patchwork.estimate_ground(cloud_in, cloud_ground, cloud_nonground, time_taken);
    const auto end = std::chrono::steady_clock::now();

    SegmentationResult result;
    result.ground = fromPcl(cloud_ground);
    result.nonground = fromPcl(cloud_nonground);
    result.segment_ms =
        std::chrono::duration<double, std::milli>(end - begin).count();
    return result;
}

}  // namespace ground_segmentation
