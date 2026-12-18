#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace obstacle_bbox {

/// 三维向量。长度单位米，坐标系与输入点云一致（默认 lidar：x 前 / y 左 / z 上）。
struct Vec3f {
    float x{0.0F};
    float y{0.0F};
    float z{0.0F};
};

/// 带簇编号的点。第 4 个 float 存放 0 起的簇编号（不是 intensity），
/// 与 euclidean_cluster 的 `clustered_pointcloud` 输出逐字节一致。
struct PointXYZC {
    float x{0.0F};
    float y{0.0F};
    float z{0.0F};
    float cluster{-1.0F};
};

/// 帧头：坐标系名 + Unix epoch 秒（与 euclidean_cluster / dora-nav 的点云约定一致）。
struct Header {
    std::string frame_id{"lidar"};
    double timestamp{0.0};
};

/// 只绕 +z 旋转的四元数，x = y = 0。
struct Quaternion {
    double x{0.0};
    double y{0.0};
    double z{0.0};
    double w{1.0};
};

/// 有向包围盒。dimensions.x 为长边、dimensions.y 为短边（与 euclidean_cluster 的 `lwh` 一致），
/// yaw 为长边方向相对 +x 轴的弧度，归一到 [-pi/2, pi/2)。
struct OrientedBox {
    Vec3f center{};
    Vec3f dimensions{};
    float yaw{0.0F};
    Vec3f corners[8]{};    ///< 0-3 底面（z = zmin），4-7 顶面，顺序与 0-3 对应
    Vec3f footprint[4]{};  ///< 底面 4 角，俯视逆时针
};

/// 质量标识：点云对该包围盒的支撑情况。
struct Quality {
    std::size_t point_count{0};
    float fill_ratio{0.0F};  ///< 0.2 m 体素占据比（表面观测通常远小于 1）
    float score{0.0F};       ///< 0..1 启发式置信度，见 docs/interface.md
    bool sparse{false};      ///< 点数少于 full_points
    bool truncated{false};   ///< 簇被 max_range 截断
    bool degenerate_yaw{false};  ///< XY 协方差近似各向同性，yaw 不可观测
    bool thin{false};            ///< 只看到一个立面，短边被补到 min_thickness

    bool valid() const { return !sparse && !truncated && !degenerate_yaw && !thin; }
};

struct Obstacle {
    int cluster_id{0};
    OrientedBox box;
    Vec3f centroid{};
    Quality quality{};
};

struct ObstacleList {
    Header header;
    std::vector<Obstacle> obstacles;
};

/// 节点配置，键名与 config/obstacle_bbox.json 一一对应。
struct BboxConfig {
    std::string frame_id{"lidar"};
    std::size_t min_cluster_points{10};
    std::size_t max_obstacles{128};
    float max_range{50.0F};
    float min_length{0.10F};
    float min_width{0.10F};
    float min_height{0.08F};
    float max_length{12.0F};
    float max_width{6.0F};
    float max_height{4.0F};
    std::size_t full_points{40};
    float voxel_size{0.2F};
    float truncated_range_margin{2.0F};
    float min_thickness{0.10F};
};

/// 每帧统计，随 `obstacle_bbox_info` 发出，供 sink 汇总时延与过滤计数。
struct FrameStats {
    std::size_t input_points{0};
    std::size_t invalid_points{0};
    std::size_t filtered_range_points{0};
    std::size_t clusters{0};
    std::size_t obstacles{0};
    std::size_t filtered_small_clusters{0};
    std::size_t filtered_size_clusters{0};
    std::size_t sparse{0};
    std::size_t truncated{0};
    std::size_t degenerate_yaw{0};
    std::size_t thin{0};
    double obb_ms{0.0};
};

}  // namespace obstacle_bbox
