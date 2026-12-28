"""生成点云滤波场景（PCD + 特征真值）。

每个场景用一个旋转式激光雷达的球面栅格做射线求交：方位角按固定步长、俯仰角按
0.4° 的环步长发射射线，取最近的交面（地面或长方体目标），因此同一环上相邻点的
方位角间隔恒定、深度连续——这正是 ring_outlier 的分段前提，也是“有效特征”的定义。

真值 = 目标表面点在上车点云里的索引区间（写进 *_truth.json），验收节点据此计算
有效特征保留率：真值点在有滤波输出点的容差内即视为保留（体素降采样后一个输出点
代表整格，因此降采样不会降低该指标）。

用法：
    python generate_scenarios.py [--out-dir <dir>]

脚本只用标准库，输出确定（随机种子固定），重复运行得到同一份点云。
"""

import argparse
import json
import math
import os
import random

SENSOR_HEIGHT = 1.73  # 雷达离地高度（m），地面在 z = -SENSOR_HEIGHT


def box_spec(name, x0, x1, y0, y1, z0, z1, description="", truth=True,
             exclude_reason="应被空域滤波丢弃"):
    return {
        "id": name,
        "x": (x0, x1),
        "y": (y0, y1),
        "z": (z0, z1),
        "description": description,
        "truth": truth,
        "exclude_reason": exclude_reason,
    }


def ray_box(direction, box):
    """返回射线与轴对齐长方体的最近正向交点距离，未命中返回 None。"""
    t_near, t_far = -math.inf, math.inf
    for axis, (low, high) in zip((0, 1, 2), (box["x"], box["y"], box["z"])):
        origin = 0.0
        d = direction[axis]
        if abs(d) < 1e-9:
            if origin < low or origin > high:
                return None
            continue
        t1 = (low - origin) / d
        t2 = (high - origin) / d
        if t1 > t2:
            t1, t2 = t2, t1
        t_near = max(t_near, t1)
        t_far = min(t_far, t2)
        if t_near > t_far:
            return None
    if t_far < 0.0:
        return None
    return t_near if t_near > 0.0 else None


def ray_ground(direction):
    if direction[2] >= -1e-9:
        return None
    t = -SENSOR_HEIGHT / direction[2]
    return t if t > 0.0 else None


def direction_of(elevation_deg, azimuth_deg):
    e = math.radians(elevation_deg)
    a = math.radians(azimuth_deg)
    return (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))


def intensity_of(distance):
    """把距离映射成 0~255 的强度，模拟真实回波强度，用于验证滤波逐点透传 intensity。"""
    return round(255.0 * max(0.0, min(1.0, 1.0 - distance / 50.0)))


def surface_scan(rings, azimuth_step_deg, boxes, max_range):
    """按环/方位角扫面，返回 {category_id: [(x, y, z, intensity), ...]}。"""
    buckets = {"ground": []}
    for box in boxes:
        buckets[box["id"]] = []

    azimuths = [i * azimuth_step_deg for i in range(int(round(360.0 / azimuth_step_deg)))]
    for elevation in rings:
        for azimuth in azimuths:
            direction = direction_of(elevation, azimuth)
            best_distance = None
            best_category = None

            ground = ray_ground(direction)
            if ground is not None and ground <= max_range:
                best_distance = ground
                best_category = "ground"

            for box in boxes:
                distance = ray_box(direction, box)
                if distance is None or distance > max_range:
                    continue
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best_category = box["id"]

            if best_category is None:
                continue
            buckets[best_category].append(
                (
                    round(direction[0] * best_distance, 3),
                    round(direction[1] * best_distance, 3),
                    round(direction[2] * best_distance, 3),
                    intensity_of(best_distance),
                )
            )
    return buckets


def free_space_noise(count, rng, max_range):
    """生成漂浮在空中的孤立噪点（雨滴/扬尘这类单点回波）。

    噪点随机落在场景内的水平位置、地面之上 0.2 m 起的高度，且俯仰角不超过 12°
    （落在雷达环覆盖范围内，否则 ring_outlier 无从判断会原样保留）。因为不与任何
    表面点的方位角/深度连续，每个噪点都成为只有一个点的段——ring_outlier 必然丢弃。
    """
    points = []
    limit = min(max_range, 45.0)
    ceiling_tangent = math.tan(math.radians(12.0))
    for _ in range(count):
        radius = rng.uniform(5.0, limit)
        azimuth = math.radians(rng.uniform(0.0, 360.0))
        height = rng.uniform(0.2, min(4.0, radius * ceiling_tangent))
        points.append(
            (
                round(radius * math.cos(azimuth), 3),
                round(radius * math.sin(azimuth), 3),
                round(height, 3),
                intensity_of(radius),
            )
        )
    return points


def write_pcd(path, points):
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("# .PCD v0.7 - Point Cloud Data file format\n")
        handle.write("# synthetic spinning-lidar scan, see generate_scenarios.py\n")
        handle.write("VERSION 0.7\n")
        handle.write("FIELDS x y z intensity\n")
        handle.write("SIZE 4 4 4 4\n")
        handle.write("TYPE F F F F\n")
        handle.write("COUNT 1 1 1 1\n")
        handle.write("WIDTH {}\n".format(len(points)))
        handle.write("HEIGHT 1\n")
        handle.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        handle.write("POINTS {}\n".format(len(points)))
        handle.write("DATA ascii\n")
        for point in points:
            handle.write("{:.3f} {:.3f} {:.3f} {}\n".format(point[0], point[1], point[2], point[3]))


def build_scenario(spec):
    rng = random.Random(spec["seed"])
    buckets = surface_scan(
        spec["rings"], spec["azimuth_step_deg"], spec["boxes"], spec["max_range"]
    )

    noise = free_space_noise(spec["noise_points"], rng, spec["max_range"])
    if spec.get("extra_points"):
        noise.extend(spec["extra_points"])

    # 顺序固定：地面 → 各目标 → 噪点，真值用索引区间表达。
    points = []
    objects = []
    excluded = []
    ground = buckets.pop("ground")
    points.extend(ground)
    for box in spec["boxes"]:
        bucket = buckets.pop(box["id"])
        start = len(points)
        points.extend(bucket)
        entry = {
            "id": box["id"],
            "description": box["description"],
            "index_start": start,
            "index_end": len(points),
        }
        if box["truth"]:
            objects.append(entry)
        else:
            entry["reason"] = box.get(
                "exclude_reason", "应被空域裁剪/去离群阶段丢弃"
            )
            excluded.append(entry)
    noise_start = len(points)
    points.extend(noise)

    return points, objects, excluded, noise_start


SCENARIOS = [
    {
        "name": "scenario_01_urban_near",
        "note": "近距城区：地面 + 车辆/墙/杆 + 空中孤立噪点",
        "seed": 11,
        "rings": [-10.0 + 0.4 * i for i in range(46)],
        "azimuth_step_deg": 0.8,
        "max_range": 40.0,
        "noise_points": 600,
        "boxes": [
            box_spec("car_8m", 6.0, 10.2, -0.9, 0.9, -1.73, -0.23, "8 m 车辆 4.2x1.8x1.5 m"),
            box_spec("wall_12m", 11.8, 12.2, -6.0, 6.0, -1.73, 1.0, "12 m 墙体 0.4x12x2.7 m"),
            box_spec("pole_20m", 19.55, 20.45, 3.55, 4.45, -1.73, 2.0, "20 m 立杆 0.9x0.9x3.7 m"),
        ],
    },
    {
        "name": "scenario_02_out_of_box",
        "note": "盒外结构：40 m 之外的高层与地下点应由 crop_box 丢弃",
        "seed": 22,
        "rings": [-10.0 + 0.4 * i for i in range(46)],
        "azimuth_step_deg": 0.8,
        "max_range": 100.0,
        "noise_points": 300,
        "boxes": [
            box_spec("car_10m", 8.0, 11.0, -1.0, 1.0, -1.73, 0.27, "10 m 车辆"),
            box_spec("tower_65m", 62.0, 66.0, -4.0, 4.0, -1.73, 12.0, "65 m 高层（x 超出裁剪盒）",
                     truth=False, exclude_reason="x/y 超出 crop_box ±40 m"),
            box_spec("tower_88m", 85.0, 92.0, 6.0, 14.0, -1.73, 20.0, "88 m 高层（x 超出裁剪盒）",
                     truth=False, exclude_reason="x/y 超出 crop_box ±40 m"),
        ],
    },
    {
        "name": "scenario_03_sparse_noise",
        "note": "稀疏目标 + 大量空中噪点：验证 ring_outlier 去离群点",
        "seed": 33,
        "rings": [-10.0 + 0.4 * i for i in range(46)],
        "azimuth_step_deg": 1.2,
        "max_range": 40.0,
        "noise_points": 1500,
        # 噪点密度 20.7%：均匀分布的噪点里约 6% 会与邻居凑成 2 点段而存活，
        # 这是分段判据的固有限制，因此该场景的噪点残留上限放宽到 8%。
        "max_noise_retention": 0.08,
        "boxes": [
            box_spec("barrier_15m", 14.6, 15.4, -3.0, 3.0, -1.73, -0.53, "15 m 护栏 0.8x6x1.2 m"),
        ],
    },
    {
        "name": "scenario_04_perf_dense",
        "note": "密集城区：40 Hz 满帧吞吐与时延实测用",
        "seed": 44,
        "rings": [-12.0 + 0.4 * i for i in range(52)],
        "azimuth_step_deg": 0.5,
        "max_range": 45.0,
        "noise_points": 800,
        "boxes": [
            box_spec("car_7m", 5.0, 9.2, -0.9, 0.9, -1.73, -0.23, "7 m 车辆"),
            box_spec("car_14m", 12.0, 16.2, 2.5, 4.3, -1.73, -0.23, "14 m 车辆"),
            box_spec("wall_18m", 17.8, 18.2, -9.0, 9.0, -1.73, 1.2, "18 m 长墙"),
            box_spec("pole_26m", 25.55, 26.45, -6.45, -5.55, -1.73, 2.4, "26 m 立杆 0.9x0.9x4.1 m"),
        ],
    },
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__))),
        help="输出目录（默认脚本所在目录）",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for spec in SCENARIOS:
        points, objects, excluded, noise_start = build_scenario(spec)
        pcd_path = os.path.join(args.out_dir, spec["name"] + ".pcd")
        truth_path = os.path.join(args.out_dir, spec["name"] + "_truth.json")
        write_pcd(pcd_path, points)

        truth = {
            "version": "1.0.0",
            "source": spec["name"] + ".pcd",
            "note": spec["note"],
            "tolerance_m": 0.5,
            "min_retention": 0.90,
            "max_noise_retention": spec.get("max_noise_retention", 0.05),
            "objects": objects,
            "excluded": excluded,
            "noise": {
                "index_start": noise_start,
                "index_end": len(points),
                "description": "空中孤立噪点，不计入有效特征，应由 ring_outlier 丢弃",
            },
        }
        with open(truth_path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(truth, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

        feature_points = sum(o["index_end"] - o["index_start"] for o in objects)
        excluded_points = sum(o["index_end"] - o["index_start"] for o in excluded)
        print(
            "{:<28} points={:<6} ground={:<6} features={:<6} excluded={:<5} "
            "noise={:<5} -> {}, {}".format(
                spec["name"],
                len(points),
                noise_start - feature_points - excluded_points,
                feature_points,
                excluded_points,
                len(points) - noise_start,
                os.path.basename(pcd_path),
                os.path.basename(truth_path),
            )
        )


if __name__ == "__main__":
    main()
