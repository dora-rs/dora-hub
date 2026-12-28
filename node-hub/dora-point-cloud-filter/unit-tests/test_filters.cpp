#include <cmath>
#include <string>
#include <vector>

#include "point_cloud_filter/filters.hpp"
#include "test_support.hpp"

using point_cloud_filter::CropBoxConfig;
using point_cloud_filter::FilterConfig;
using point_cloud_filter::MaxPointsConfig;
using point_cloud_filter::PointXYZI;
using point_cloud_filter::RingOutlierConfig;
using point_cloud_filter::TemporalConfig;
using point_cloud_filter::TemporalGate;
using point_cloud_filter::VoxelGridConfig;

namespace {

PointXYZI makePoint(float x, float y, float z, float intensity = 0.0F) {
    return PointXYZI{x, y, z, intensity};
}

void testCropBox() {
    CropBoxConfig config;
    config.min_x = -1.0F;
    config.min_y = -1.0F;
    config.min_z = -1.0F;
    config.max_x = 1.0F;
    config.max_y = 1.0F;
    config.max_z = 1.0F;
    config.negative = false;

    const std::vector<PointXYZI> input = {
        makePoint(0.0F, 0.0F, 0.0F),    // 盒内
        makePoint(2.0F, 0.0F, 0.0F),    // x 超上界
        makePoint(1.0F, 0.0F, 0.0F),    // 恰在边界：上游用严格不等式，丢弃
        makePoint(0.0F, -1.5F, 0.0F),   // y 超下界
    };
    std::vector<PointXYZI> output;
    point_cloud_filter::applyCropBox(config, input, output);
    CHECK(output.size() == 1);
    CHECK(output[0].x == 0.0F);

    config.negative = true;
    point_cloud_filter::applyCropBox(config, input, output);
    CHECK(output.size() == 2);
    CHECK(output[0].x == 2.0F);
    CHECK(output[1].y == -1.5F);
}

void testVoxelGrid() {
    VoxelGridConfig config;
    config.leaf_size_x = 0.5F;
    config.leaf_size_y = 0.5F;
    config.leaf_size_z = 0.2F;

    const std::vector<PointXYZI> input = {
        makePoint(0.1F, 0.1F, 0.01F, 1.0F),
        makePoint(0.2F, 0.2F, 0.05F, 3.0F),
        makePoint(0.6F, 0.1F, 0.01F, 5.0F),
    };
    std::vector<PointXYZI> output;
    point_cloud_filter::applyVoxelGrid(config, input, output);
    CHECK(output.size() == 2);
    CHECK_NEAR(output[0].x, 0.15, 1e-5);
    CHECK_NEAR(output[0].y, 0.15, 1e-5);
    CHECK_NEAR(output[0].z, 0.03, 1e-5);
    CHECK_NEAR(output[0].intensity, 2.0, 1e-5);  // PCL VoxelGrid 同样对 intensity 取均值
    CHECK_NEAR(output[1].x, 0.6, 1e-5);
}

void testMaxPoints() {
    MaxPointsConfig config;
    config.max_points = 4;

    std::vector<PointXYZI> input;
    for (int i = 0; i < 10; ++i) {
        input.push_back(makePoint(static_cast<float>(i), 0.0F, 0.0F));
    }
    std::vector<PointXYZI> output;
    point_cloud_filter::applyMaxPoints(config, input, output);
    CHECK(output.size() == 4);
    // step = 10/4 = 2.5 → 索引 0, 2, 5, 7
    CHECK(output[0].x == 0.0F);
    CHECK(output[1].x == 2.0F);
    CHECK(output[2].x == 5.0F);
    CHECK(output[3].x == 7.0F);

    config.max_points = 20;
    point_cloud_filter::applyMaxPoints(config, input, output);
    CHECK(output.size() == input.size());
}

/// 同一环（俯仰角 0°）内的点：方位角相邻且深度一致的点成段保留，孤立点成不了段被丢。
void testRingOutlier() {
    RingOutlierConfig config;
    config.elevation_min_deg = -25.0F;
    config.elevation_max_deg = 15.0F;
    config.elevation_resolution_deg = 0.4F;
    config.max_rings = 128;
    config.azimuth_gap_deg = 1.0F;
    config.distance_ratio = 1.1F;
    config.depth_criterion = "range";
    config.min_segment_points = 2;

    const double degrees = 3.14159265358979323846 / 180.0;
    auto atAngle = [degrees](double radius, double angle_deg) {
        return makePoint(static_cast<float>(radius * std::cos(angle_deg * degrees)),
                         static_cast<float>(radius * std::sin(angle_deg * degrees)), 0.0F);
    };

    std::vector<PointXYZI> input = {
        atAngle(10.0, 0.0),
        atAngle(10.0, 0.2),
        atAngle(10.0, 0.4),
        atAngle(10.0, 90.0),  // 与上一段方位角隔 89.6°：自成一段且只有 1 点 → 丢弃
    };
    std::vector<PointXYZI> output;
    point_cloud_filter::applyRingOutlier(config, input, output);
    CHECK(output.size() == 3);

    // 深度突变（10 m → 12 m，比值 1.2 > 1.1）把相邻点切成两个单点段，两段都不足 2 点。
    const std::vector<PointXYZI> jump = {
        atAngle(10.0, 1.0),
        atAngle(12.0, 1.2),
    };
    point_cloud_filter::applyRingOutlier(config, jump, output);
    CHECK(output.empty());

    // 俯仰角落在环覆盖范围外的点无从判断，原样保留。
    const std::vector<PointXYZI> overhead = {
        makePoint(0.1F, 0.0F, 5.0F),  // 俯仰角 ≈ 88.9°，超过 elevation_max_deg
    };
    point_cloud_filter::applyRingOutlier(config, overhead, output);
    CHECK(output.size() == 1);

    // 复刻上游 z 比值判据：z 同为负时该式恒不成立，整段被切碎 → 全部丢弃。
    config.depth_criterion = "z";
    const std::vector<PointXYZI> negative_z = {
        makePoint(10.0F, 0.0F, -1.7F),
        makePoint(10.0F, 0.035F, -1.7F),
    };
    point_cloud_filter::applyRingOutlier(config, negative_z, output);
    CHECK(output.empty());
}

void testTemporalGate() {
    TemporalConfig config;
    config.enabled = true;
    config.max_rate_hz = 30.0;
    config.max_stamp_gap_s = 0.5;

    TemporalGate gate(config);
    CHECK(gate.accept(100.0));    // 首帧
    CHECK(!gate.accept(100.025));  // 40 Hz 的下一帧 → 太快
    CHECK(gate.accept(100.05));
    CHECK(!gate.accept(100.075));
    CHECK(gate.accept(100.1));
    CHECK(gate.droppedFrames() == 2);
    CHECK(gate.resyncs() == 0);

    // 断流超过 max_stamp_gap_s：重置计时并接受，不累加丢帧数。
    CHECK(gate.accept(101.0));
    CHECK(gate.resyncs() == 1);
    CHECK(gate.droppedFrames() == 2);

    // 时间戳回退：同样按新序列处理。
    CHECK(gate.accept(50.0));
    CHECK(gate.resyncs() == 2);

    TemporalConfig unlimited;
    unlimited.max_rate_hz = 0.0;
    TemporalGate unlimited_gate(unlimited);
    CHECK(unlimited_gate.accept(1.0));
    CHECK(unlimited_gate.accept(1.0));  // 不限速时重复时间戳也放行
    CHECK(unlimited_gate.droppedFrames() == 0);
}

void testValidateConfig() {
    FilterConfig config;
    std::string error;
    CHECK(point_cloud_filter::validateConfig(config, error));

    FilterConfig bad_crop = config;
    bad_crop.crop_box.min_x = 10.0F;
    bad_crop.crop_box.max_x = -10.0F;
    CHECK(!point_cloud_filter::validateConfig(bad_crop, error));
    CHECK(!error.empty());

    FilterConfig bad_ring = config;
    bad_ring.ring_outlier.depth_criterion = "euclidean";
    CHECK(!point_cloud_filter::validateConfig(bad_ring, error));

    FilterConfig bad_voxel = config;
    bad_voxel.voxel_grid.leaf_size_z = 0.0F;
    CHECK(!point_cloud_filter::validateConfig(bad_voxel, error));

    FilterConfig bad_temporal = config;
    bad_temporal.temporal.max_rate_hz = -1.0;
    CHECK(!point_cloud_filter::validateConfig(bad_temporal, error));
}

}  // namespace

int main() {
    testCropBox();
    testVoxelGrid();
    testMaxPoints();
    testRingOutlier();
    testTemporalGate();
    testValidateConfig();
    return test_support::finish("test_filters");
}
