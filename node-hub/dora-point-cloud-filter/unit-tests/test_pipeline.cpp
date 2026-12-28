#include <cmath>
#include <string>
#include <vector>

#include "point_cloud_filter/pipeline.hpp"
#include "test_support.hpp"

using point_cloud_filter::FilterConfig;
using point_cloud_filter::FilterPipeline;
using point_cloud_filter::PointCloudFrame;
using point_cloud_filter::PointXYZI;

namespace {

PointXYZI makePoint(float x, float y, float z) {
    return PointXYZI{x, y, z, 0.0F};
}

FilterConfig makeConfig() {
    FilterConfig config;
    config.temporal.enabled = true;
    config.temporal.max_rate_hz = 30.0;
    config.temporal.max_stamp_gap_s = 0.5;

    config.crop_box.enabled = true;
    config.crop_box.min_x = -5.0F;
    config.crop_box.min_y = -5.0F;
    config.crop_box.min_z = -5.0F;
    config.crop_box.max_x = 5.0F;
    config.crop_box.max_y = 5.0F;
    config.crop_box.max_z = 5.0F;

    config.ring_outlier.enabled = false;
    config.voxel_grid.enabled = true;
    config.voxel_grid.leaf_size_x = 1.0F;
    config.voxel_grid.leaf_size_y = 1.0F;
    config.voxel_grid.leaf_size_z = 1.0F;
    config.max_points.enabled = false;
    return config;
}

PointCloudFrame makeFrame(double timestamp) {
    PointCloudFrame frame;
    frame.header.timestamp = timestamp;
    frame.points = {
        makePoint(0.0F, 0.0F, 0.0F),
        makePoint(10.0F, 0.0F, 0.0F),  // 裁剪盒外
        makePoint(0.1F, 0.1F, 0.1F),
        makePoint(0.2F, 0.2F, 0.2F),   // 与前一点落在同一体素
    };
    return frame;
}

void testStageAccounting() {
    FilterPipeline pipeline(makeConfig());
    const point_cloud_filter::FrameResult result = pipeline.process(makeFrame(100.0));

    CHECK(result.accepted);
    CHECK(result.input_count == 4);
    CHECK(result.kept_count == 1);
    CHECK(result.stages.size() == 3);

    // 阶段顺序固定：时域 → 裁剪 → 体素（本配置关闭了环形去除与点数上限）。
    CHECK(result.stages[0].name == "temporal");
    CHECK(result.stages[1].name == "crop_box");
    CHECK(result.stages[2].name == "voxel_grid");
    CHECK(result.stages[1].dropped() == 1);
    CHECK(result.stages[2].dropped() == 2);

    std::size_t stage_dropped = 0;
    for (const auto& stage : result.stages) {
        stage_dropped += stage.dropped();
        CHECK(stage.in >= stage.out);
    }
    CHECK(stage_dropped == result.input_count - result.kept_count);

    // 体素中心是三个点的均值（(0,0,0) + (0.1,0.1,0.1) + (0.2,0.2,0.2)）/3
    CHECK_NEAR(result.points[0].x, 0.1, 1e-5);

    const point_cloud_filter::CumulativeStats& cumulative = pipeline.cumulative();
    CHECK(cumulative.frames == 1);
    CHECK(cumulative.accepted_frames == 1);
    CHECK(cumulative.input == 4);
    CHECK(cumulative.kept == 1);
}

void testTemporalDropFrame() {
    FilterPipeline pipeline(makeConfig());
    const point_cloud_filter::FrameResult first = pipeline.process(makeFrame(100.0));
    CHECK(first.accepted);

    // 40 Hz 的下一帧：时域门控整帧丢弃，后续空域阶段不执行。
    const point_cloud_filter::FrameResult dropped = pipeline.process(makeFrame(100.025));
    CHECK(!dropped.accepted);
    CHECK(dropped.kept_count == 0);
    CHECK(dropped.points.empty());
    CHECK(dropped.stages.size() == 1);
    CHECK(dropped.stages[0].name == "temporal");
    CHECK(dropped.stages[0].dropped() == 4);

    const point_cloud_filter::CumulativeStats& cumulative = pipeline.cumulative();
    CHECK(cumulative.frames == 2);
    CHECK(cumulative.accepted_frames == 1);
    CHECK(cumulative.dropped_frames == 1);
    CHECK(cumulative.input == 8);
    CHECK(cumulative.kept == 1);
}

void testAllStagesDisabled() {
    FilterConfig config = makeConfig();
    config.temporal.enabled = false;
    config.crop_box.enabled = false;
    config.voxel_grid.enabled = false;
    config.ring_outlier.enabled = false;
    config.max_points.enabled = false;

    FilterPipeline pipeline(config);
    const point_cloud_filter::FrameResult result = pipeline.process(makeFrame(100.0));
    CHECK(result.accepted);
    CHECK(result.kept_count == result.input_count);
    CHECK(result.stages.size() == 1);  // 只剩时域一段（in == out）
    CHECK(result.stages[0].dropped() == 0);
}

}  // namespace

int main() {
    testStageAccounting();
    testTemporalDropFrame();
    testAllStagesDisabled();
    return test_support::finish("test_pipeline");
}
