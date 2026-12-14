#include <cmath>
#include <cstddef>
#include <vector>

#include "euclidean_cluster/bounding_box.hpp"
#include "test_support.hpp"

namespace {

constexpr float kPi = 3.14159265358979323846F;

using euclidean_cluster::BoundingBox;
using euclidean_cluster::BoundingBoxCalculator;
using euclidean_cluster::PointXYZI;

std::vector<PointXYZI> makeRectangle(float center_x, float center_y, float angle) {
    std::vector<PointXYZI> points;
    const float cos_angle = std::cos(angle);
    const float sin_angle = std::sin(angle);
    for (int i = -10; i <= 10; ++i) {
        for (int j = -5; j <= 5; ++j) {
            const float u = static_cast<float>(i) * 0.1F;
            const float v = static_cast<float>(j) * 0.1F;
            const float x = center_x + u * cos_angle - v * sin_angle;
            const float y = center_y + u * sin_angle + v * cos_angle;
            // 只有轮廓贴近地面，内部点抬高：与真实激光看到的墙面一致。
            const bool perimeter = (i == -10 || i == 10 || j == -5 || j == 5);
            points.push_back(PointXYZI{x, y, perimeter ? 0.1F : 0.5F, 0.0F});
        }
    }
    return points;
}

void testAxisAlignedBox() {
    const BoundingBoxCalculator calculator;
    const BoundingBox box = calculator.compute(makeRectangle(8.0F, 2.0F, 0.0F));
    CHECK_NEAR(box.size.x, 2.0, 0.06);
    CHECK_NEAR(box.size.y, 1.0, 0.06);
    CHECK_NEAR(box.size.z, 0.4, 0.01);
    CHECK_NEAR(box.center.x, 8.0, 0.1);
    CHECK_NEAR(box.center.y, 2.0, 0.1);
    CHECK(box.size.x >= box.size.y);
}

void testRotatedBox() {
    const BoundingBoxCalculator calculator;
    const float angle = 30.0F / 180.0F * kPi;
    const BoundingBox box = calculator.compute(makeRectangle(10.0F, 10.0F, angle));

    CHECK_NEAR(box.size.x, 2.0, 0.2);
    CHECK_NEAR(box.size.y, 1.0, 0.2);
    CHECK_NEAR(box.center.x, 10.0, 0.2);
    CHECK_NEAR(box.center.y, 10.0, 0.2);

    // 矩形方向按 90° 周期等价，检查主方向与 30° 同余。
    const float difference = std::remainder(box.angle - angle, kPi * 0.5F);
    CHECK_NEAR(difference, 0.0, 0.12);
}

void testEmptyAndDegenerate() {
    const BoundingBoxCalculator calculator;
    const BoundingBox empty = calculator.compute({});
    CHECK(empty.size.x == 0.0F);
    CHECK(empty.center.x == 0.0F);

    const std::vector<PointXYZI> single = {PointXYZI{1.0F, 2.0F, 3.0F, 0.0F}};
    const BoundingBox point_box = calculator.compute(single);
    CHECK_NEAR(point_box.size.x, 0.0, 1e-6);
    CHECK_NEAR(point_box.size.y, 0.0, 1e-6);
    CHECK_NEAR(point_box.size.z, 0.0, 1e-6);
    CHECK_NEAR(point_box.center.x, 1.0, 1e-6);
    CHECK_NEAR(point_box.center.y, 2.0, 1e-6);
}

void testNoLowPointsStillReturnsBox() {
    // 所有点等高时 Hough 栅格为空，原始实现对 idx_max = -1 仍继续计算，主方向为 -1°。
    const BoundingBoxCalculator calculator;
    std::vector<PointXYZI> points;
    for (int i = 0; i < 5; ++i) {
        points.push_back(PointXYZI{static_cast<float>(i) * 1.0F, 0.0F, 1.0F, 0.0F});
    }
    const BoundingBox box = calculator.compute(points);
    CHECK_NEAR(box.size.x, 4.0, 0.01);
    CHECK_NEAR(box.size.y, 0.0, 0.1);
    CHECK_NEAR(box.size.z, 0.0, 1e-5);
    CHECK_NEAR(box.center.x, 2.0, 0.01);
}

}  // namespace

int main() {
    testAxisAlignedBox();
    testRotatedBox();
    testEmptyAndDegenerate();
    testNoLowPointsStillReturnsBox();
    return test_support::finish("test_bounding_box");
}
