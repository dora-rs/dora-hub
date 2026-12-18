#include "obstacle_bbox/obb.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

namespace obstacle_bbox {

namespace {

constexpr float kPi = 3.14159265358979323846F;
constexpr float kHalfPi = 0.5F * kPi;

/// 主方向搜索最多用这么多点（大簇抽稀），避免时延随点数线性膨胀。
constexpr std::size_t kMaxSearchPoints = 8000;
/// 凸包边最多取这么多条作为候选朝向（正常点簇的凸包只有几个点）。
constexpr std::size_t kMaxHullEdges = 90;

/// 俯视投影范围：把点投到 (cos yaw, sin yaw) / (-sin yaw, cos yaw) 方向上取 min/max。
struct Extents {
    double u_min{0.0};
    double u_max{0.0};
    double v_min{0.0};
    double v_max{0.0};
};

Extents projectExtents(const std::vector<PointXYZC>& points, double yaw) {
    const double cos_yaw = std::cos(yaw);
    const double sin_yaw = std::sin(yaw);
    Extents extents{std::numeric_limits<double>::max(), std::numeric_limits<double>::lowest(),
                    std::numeric_limits<double>::max(), std::numeric_limits<double>::lowest()};
    for (const PointXYZC& point : points) {
        const double u = point.x * cos_yaw + point.y * sin_yaw;
        const double v = -point.x * sin_yaw + point.y * cos_yaw;
        extents.u_min = std::min(extents.u_min, u);
        extents.u_max = std::max(extents.u_max, u);
        extents.v_min = std::min(extents.v_min, v);
        extents.v_max = std::max(extents.v_max, v);
    }
    return extents;
}

Extents projectExtents(const std::vector<const PointXYZC*>& points, double yaw) {
    const double cos_yaw = std::cos(yaw);
    const double sin_yaw = std::sin(yaw);
    Extents extents{std::numeric_limits<double>::max(), std::numeric_limits<double>::lowest(),
                    std::numeric_limits<double>::max(), std::numeric_limits<double>::lowest()};
    for (const PointXYZC* point : points) {
        const double u = point->x * cos_yaw + point->y * sin_yaw;
        const double v = -point->x * sin_yaw + point->y * cos_yaw;
        extents.u_min = std::min(extents.u_min, u);
        extents.u_max = std::max(extents.u_max, u);
        extents.v_min = std::min(extents.v_min, v);
        extents.v_max = std::max(extents.v_max, v);
    }
    return extents;
}

/// 在 center_yaw 为中心的两个半径上取候选朝向（凸包边方向 + 局部细化）。
struct Point2 {
    double x{0.0};
    double y{0.0};
};

struct YawCandidate {
    double yaw{0.0};
    double area{0.0};
    double minor{0.0};
};

double cross(const Point2& origin, const Point2& a, const Point2& b) {
    return (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x);
}

/// XY 凸包（Andrew monotone chain），逆时针、无重复端点、去掉共线点。
std::vector<Point2> convexHull(std::vector<Point2> points) {
    std::sort(points.begin(), points.end(), [](const Point2& a, const Point2& b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    points.erase(std::unique(points.begin(), points.end(),
                             [](const Point2& a, const Point2& b) {
                                 return a.x == b.x && a.y == b.y;
                             }),
                 points.end());
    if (points.size() < 3) {
        return points;
    }

    std::vector<Point2> hull(2 * points.size());
    std::size_t size = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        while (size >= 2 && cross(hull[size - 2], hull[size - 1], points[i]) <= 0.0) {
            --size;
        }
        hull[size++] = points[i];
    }
    const std::size_t lower_size = size + 1;
    for (std::size_t i = points.size() - 1; i-- > 0;) {
        while (size >= lower_size && cross(hull[size - 2], hull[size - 1], points[i]) <= 0.0) {
            --size;
        }
        hull[size++] = points[i];
    }
    hull.resize(size - 1);
    return hull;
}

YawCandidate evaluateYaw(const std::vector<const PointXYZC*>& points, double yaw) {
    const Extents extents = projectExtents(points, yaw);
    const double length = extents.u_max - extents.u_min;
    const double width = extents.v_max - extents.v_min;
    return YawCandidate{yaw, length * width, std::min(length, width)};
}

/// 在候选里选朝向：面积不超过最小值 0.1% 的候选中，取短边最长的一个。
///
/// 单帧点云只看到目标的一两个立面，簇的凸包近似直角三角形；三角形的最小外接矩形在
/// 三条贴边朝向上面积完全相同（面积函数在并列处是平的），纯"面积最小"会随机落到斜切
/// 那个矩形。另一方面，矩形一旦被转过 θ，两条边同时变长（面积线性增长），所以"短边最长"
/// 只能在真正的并列里当裁决：容差因此取 0.1%（约 0.02°）而不是更宽的百分比。
double pickYaw(const std::vector<YawCandidate>& candidates, double fallback_yaw) {
    if (candidates.empty()) {
        return fallback_yaw;
    }
    double min_area = std::numeric_limits<double>::max();
    for (const YawCandidate& candidate : candidates) {
        min_area = std::min(min_area, candidate.area);
    }
    double best_minor = -1.0;
    double best_yaw = fallback_yaw;
    for (const YawCandidate& candidate : candidates) {
        if (candidate.area <= min_area * 1.001 + 1e-12 && candidate.minor > best_minor) {
            best_minor = candidate.minor;
            best_yaw = candidate.yaw;
        }
    }
    return best_yaw;
}

/// 朝向估计：最小外接矩形必有一条边与凸包某条边共线，因此候选朝向直接取凸包边方向
/// （精确解，不依赖网格），再以 ±1° / 0.05° 做局部细化。凸包退化（点数 < 3）时退回 PCA。
double estimateYaw(const std::vector<const PointXYZC*>& points, double pca_yaw) {
    std::vector<Point2> hull_input;
    hull_input.reserve(points.size());
    for (const PointXYZC* point : points) {
        hull_input.push_back(Point2{point->x, point->y});
    }
    const std::vector<Point2> hull = convexHull(std::move(hull_input));
    if (hull.size() < 3) {
        return pca_yaw;
    }

    const std::size_t edges = hull.size();
    const std::size_t stride = std::max<std::size_t>(1, edges / kMaxHullEdges);
    std::vector<YawCandidate> candidates;
    candidates.reserve(edges / stride + 1);
    for (std::size_t i = 0; i < edges; i += stride) {
        const Point2& from = hull[i];
        const Point2& to = hull[(i + 1) % edges];
        const double dx = to.x - from.x;
        const double dy = to.y - from.y;
        if (std::fabs(dx) < 1e-12 && std::fabs(dy) < 1e-12) {
            continue;
        }
        candidates.push_back(evaluateYaw(points, std::atan2(dy, dx)));
    }
    if (candidates.empty()) {
        return pca_yaw;
    }
    const double coarse_yaw = pickYaw(candidates, pca_yaw);

    // 细化：网格含 0 步，保证粗选解本身参与比较。
    std::vector<YawCandidate> fine;
    fine.reserve(41);
    for (int step = -20; step <= 20; ++step) {
        fine.push_back(evaluateYaw(
            points, coarse_yaw + static_cast<double>(step) * 0.05 * kPi / 180.0));
    }
    return pickYaw(fine, coarse_yaw);
}

/// 大簇抽稀：主方向搜索用，最终尺寸仍由全部点决定。
std::vector<const PointXYZC*> searchSubset(const std::vector<PointXYZC>& points) {
    std::vector<const PointXYZC*> subset;
    const std::size_t stride =
        points.size() > kMaxSearchPoints ? points.size() / kMaxSearchPoints : 1;
    subset.reserve(points.size() / stride + 1);
    for (std::size_t i = 0; i < points.size(); i += stride) {
        subset.push_back(&points[i]);
    }
    return subset;
}

/// 归一化到 [-pi/2, pi/2)：长边方向与 +x 的夹角对 180° 周期等价。
float normalizeYaw(double yaw) {
    double value = std::fmod(yaw, static_cast<double>(kPi));
    if (value >= kHalfPi) {
        value -= kPi;
    } else if (value < -kHalfPi) {
        value += kPi;
    }
    return static_cast<float>(value);
}

}  // namespace

Quaternion yawToQuaternion(float yaw) {
    Quaternion quaternion;
    const double half = 0.5 * static_cast<double>(yaw);
    quaternion.x = 0.0;
    quaternion.y = 0.0;
    quaternion.z = std::sin(half);
    quaternion.w = std::cos(half);
    return quaternion;
}

OrientedBox estimateOrientedBox(const std::vector<PointXYZC>& points, bool& degenerate_yaw) {
    OrientedBox box;
    degenerate_yaw = true;
    if (points.empty()) {
        return box;
    }

    double mean_x = 0.0;
    double mean_y = 0.0;
    float z_min = std::numeric_limits<float>::max();
    float z_max = std::numeric_limits<float>::lowest();
    for (const PointXYZC& point : points) {
        mean_x += point.x;
        mean_y += point.y;
        z_min = std::min(z_min, point.z);
        z_max = std::max(z_max, point.z);
    }
    const double count = static_cast<double>(points.size());
    mean_x /= count;
    mean_y /= count;

    double sxx = 0.0;
    double sxy = 0.0;
    double syy = 0.0;
    for (const PointXYZC& point : points) {
        const double dx = point.x - mean_x;
        const double dy = point.y - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    sxx /= count;
    sxy /= count;
    syy /= count;

    const double trace = sxx + syy;
    const double diff = sxx - syy;
    const double discriminant = std::sqrt(diff * diff + 4.0 * sxy * sxy);
    const double lambda_major = 0.5 * (trace + discriminant);
    const double lambda_minor = 0.5 * (trace - discriminant);
    degenerate_yaw = lambda_major <= 1e-9 || (lambda_major - lambda_minor) <= 1e-3 * lambda_major;

    const double pca_yaw = 0.5 * std::atan2(2.0 * sxy, diff);
    const std::vector<const PointXYZC*> subset = searchSubset(points);
    const double yaw = estimateYaw(subset, pca_yaw);
    const Extents extents = projectExtents(points, yaw);

    double length = extents.u_max - extents.u_min;
    double width = extents.v_max - extents.v_min;
    double final_yaw = yaw;
    double u_center = 0.5 * (extents.u_min + extents.u_max);
    double v_center = 0.5 * (extents.v_min + extents.v_max);
    if (width > length) {
        // 长边换到 u 轴：新坐标系 u' = v、v' = -u，等价于盒子整体转 +90°。
        std::swap(length, width);
        const double new_u_center = v_center;
        const double new_v_center = -u_center;
        u_center = new_u_center;
        v_center = new_v_center;
        final_yaw += 0.5 * kPi;
    }

    const double cos_yaw = std::cos(final_yaw);
    const double sin_yaw = std::sin(final_yaw);
    box.center.x = static_cast<float>(u_center * cos_yaw - v_center * sin_yaw);
    box.center.y = static_cast<float>(u_center * sin_yaw + v_center * cos_yaw);
    box.center.z = 0.5F * (z_min + z_max);
    box.dimensions.x = static_cast<float>(length);
    box.dimensions.y = static_cast<float>(width);
    box.dimensions.z = z_max - z_min;
    box.yaw = normalizeYaw(final_yaw);
    updateBoxCorners(box);

    return box;
}

void updateBoxCorners(OrientedBox& box) {
    // 角点顺序：0-3 底面逆时针（俯视），4-7 顶面与 0-3 一一对应。
    const float corner_u[4] = {-1.0F, 1.0F, 1.0F, -1.0F};
    const float corner_v[4] = {-1.0F, -1.0F, 1.0F, 1.0F};
    const float cos_yaw = std::cos(box.yaw);
    const float sin_yaw = std::sin(box.yaw);
    const float half_l = 0.5F * box.dimensions.x;
    const float half_w = 0.5F * box.dimensions.y;
    const float half_h = 0.5F * box.dimensions.z;
    for (int i = 0; i < 4; ++i) {
        const float su = corner_u[i] * half_l;
        const float sv = corner_v[i] * half_w;
        Vec3f bottom{box.center.x + cos_yaw * su - sin_yaw * sv,
                     box.center.y + sin_yaw * su + cos_yaw * sv,
                     box.center.z - half_h};
        box.footprint[i] = bottom;
        box.corners[i] = bottom;
        box.corners[i + 4] = Vec3f{bottom.x, bottom.y, box.center.z + half_h};
    }
}

float voxelFillRatio(const std::vector<PointXYZC>& points, const OrientedBox& box,
                     float voxel_size) {
    if (points.empty() || voxel_size <= 0.0F) {
        return 0.0F;
    }
    const double length = std::max(static_cast<double>(box.dimensions.x), 1e-3);
    const double width = std::max(static_cast<double>(box.dimensions.y), 1e-3);
    const double height = std::max(static_cast<double>(box.dimensions.z), 1e-3);
    const std::int64_t nx = std::max<std::int64_t>(1, static_cast<std::int64_t>(
                                                          std::ceil(length / voxel_size)));
    const std::int64_t ny = std::max<std::int64_t>(1, static_cast<std::int64_t>(
                                                          std::ceil(width / voxel_size)));
    const std::int64_t nz = std::max<std::int64_t>(1, static_cast<std::int64_t>(
                                                          std::ceil(height / voxel_size)));
    const double total = static_cast<double>(nx) * static_cast<double>(ny) *
                         static_cast<double>(nz);
    if (total <= 0.0 || total > 4.0e6) {
        return 0.0F;
    }

    const double cos_yaw = std::cos(box.yaw);
    const double sin_yaw = std::sin(box.yaw);
    std::unordered_set<std::uint64_t> occupied;
    occupied.reserve(points.size());
    for (const PointXYZC& point : points) {
        const double dx = point.x - box.center.x;
        const double dy = point.y - box.center.y;
        const double dz = point.z - box.center.z;
        const double u = dx * cos_yaw + dy * sin_yaw + 0.5 * length;
        const double v = -dx * sin_yaw + dy * cos_yaw + 0.5 * width;
        const double w = dz + 0.5 * height;
        const std::int64_t i = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(std::floor(u / voxel_size)), 0, nx - 1);
        const std::int64_t j = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(std::floor(v / voxel_size)), 0, ny - 1);
        const std::int64_t k = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(std::floor(w / voxel_size)), 0, nz - 1);
        occupied.insert((static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(ny) +
                         static_cast<std::uint64_t>(j)) *
                            static_cast<std::uint64_t>(nz) +
                        static_cast<std::uint64_t>(k));
    }

    return static_cast<float>(static_cast<double>(occupied.size()) / total);
}

}  // namespace obstacle_bbox
