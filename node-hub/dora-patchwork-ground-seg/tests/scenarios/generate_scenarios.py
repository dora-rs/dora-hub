#!/usr/bin/env python3
"""生成 pilot-1/tests/scenarios 下的离线雷达场景（PCD v0.7 二进制）。

仅用于生成 dataflow 的输入数据，不参与任何验收判定：地面/非地面的结论只在
`dora run` 的数据流里由 ground_sink 核对。

做法：以传感器为原点做射线投射（elevation -25°..+15°，azimuth 0.5° 步长），
与地面平面 / 立方体 / 竖直墙面求交，取最近的交点作为回波点，模拟一台 64 线
机械式激光雷达打到地面与目标上的分布。地面法向、坡面角度、目标位置都是解析值，
因此可以在 dataflow 里用平面方程抽查地面点。

用法：python generate_scenarios.py [输出目录]
"""

import math
import os
import sys

import numpy as np

SENSOR_HEIGHT = 1.723  # 与 Patchwork++ 默认 sensor_height 一致
MIN_RANGE = 2.0  # 传感器近距盲区
ELEVATION_START_DEG = -25.0
ELEVATION_END_DEG = 15.0
ELEVATION_STEP_DEG = 0.4
AZIMUTH_STEP_DEG = 0.5

GROUND_INTENSITY = 0.35
OBJECT_INTENSITY = 0.85
WALL_INTENSITY = 0.60


def make_rays():
    elevations = np.arange(ELEVATION_START_DEG, ELEVATION_END_DEG, ELEVATION_STEP_DEG) * math.pi / 180.0
    azimuths = np.arange(0.0, 360.0, AZIMUTH_STEP_DEG) * math.pi / 180.0
    grid_az, grid_el = np.meshgrid(azimuths, elevations)
    az = grid_az.ravel()
    el = grid_el.ravel()
    directions = np.stack(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1
    )
    return directions


def ground_hit_t(directions, plane_a, plane_b, plane_c):
    """射线与平面 z = a*x + b*y + c 的交点参数 t（无交点或反向为 inf）。"""
    denominator = directions[:, 2] - plane_a * directions[:, 0] - plane_b * directions[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = plane_c / denominator
    t = np.where(np.isfinite(t) & (t > 0.0), t, np.inf)
    return t


def box_hit_t(directions, box):
    """射线与轴对齐立方体的最近交点参数 t（slab 法，无交点为 inf）。"""
    x0, x1, y0, y1, z0, z1 = box
    lower = np.array([x0, y0, z0], dtype=np.float64)
    upper = np.array([x1, y1, z1], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = lower[None, :] / directions
        t2 = upper[None, :] / directions
    t_near = np.nanmax(np.minimum(t1, t2), axis=1)
    t_far = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (t_far >= t_near) & (t_near > 0.0)
    return np.where(hit, t_near, np.inf)


def build_scene(name, ground, boxes, walls, max_range):
    """ground=(a,b,c) 平面；boxes/walls 是 (x0,x1,y0,y1,z0,z1) 立方体列表。"""
    directions = make_rays()
    surfaces = []
    a, b, c = ground
    surfaces.append((ground_hit_t(directions, a, b, c), GROUND_INTENSITY))
    for box in boxes:
        surfaces.append((box_hit_t(directions, box), OBJECT_INTENSITY))
    for wall in walls:
        surfaces.append((box_hit_t(directions, wall), WALL_INTENSITY))

    best_t = np.full(directions.shape[0], np.inf)
    best_intensity = np.zeros(directions.shape[0])
    for t, intensity in surfaces:
        closer = t < best_t
        best_t = np.where(closer, t, best_t)
        best_intensity = np.where(closer, intensity, best_intensity)

    valid = np.isfinite(best_t)
    points = directions * best_t[:, None]
    horizontal = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2)
    valid &= (horizontal >= MIN_RANGE) & (horizontal <= max_range)
    valid &= np.isfinite(points[:, 0]) & np.isfinite(points[:, 1]) & np.isfinite(points[:, 2])

    points = points[valid].astype(np.float32)
    intensities = best_intensity[valid].astype(np.float32)
    data = np.empty((points.shape[0], 4), dtype=np.float32)
    data[:, 0:3] = points
    data[:, 3] = intensities
    print(
        f"[generate] {name}: {data.shape[0]} points, ground plane "
        f"z = {a:.4f}*x + {b:.4f}*y + {c:.4f}, max_range={max_range} m"
    )
    return data


def write_pcd(path, data):
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {data.shape[0]}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {data.shape[0]}\n"
        "DATA binary\n"
    )
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(data.astype(np.float32).tobytes())


def cuboid(x0, x1, y0, y1, z0, z1):
    return (x0, x1, y0, y1, z0, z1)


def main():
    output_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__))
    )
    os.makedirs(output_dir, exist_ok=True)
    base = -SENSOR_HEIGHT  # 传感器正下方的地面高度

    # ── 场景 1：平地 + 近距目标 ────────────────────────────────
    flat = (0.0, 0.0, base)
    scene = build_scene(
        "scenario_01_flat_near",
        flat,
        boxes=[
            cuboid(6.0, 8.4, -1.2, 1.2, base, base + 1.4),    # 车辆
            cuboid(3.0, 3.4, -8.0, -3.0, base, base + 2.0),   # 墙垛
        ],
        walls=[],
        max_range=25.0,
    )
    write_pcd(os.path.join(output_dir, "scenario_01_flat_near.pcd"), scene)

    # ── 场景 2：平地 + 多目标/远距（8~40 m）───────────────────
    scene = build_scene(
        "scenario_02_flat_urban",
        flat,
        boxes=[
            cuboid(8.0, 10.2, -2.0, 0.4, base, base + 1.5),
            cuboid(14.0, 16.0, 5.0, 7.5, base, base + 1.1),
            cuboid(22.0, 23.0, -6.0, -5.0, base, base + 1.8),
            cuboid(30.0, 31.2, 3.0, 4.0, base, base + 0.9),
            cuboid(40.0, 41.0, -2.0, -1.0, base, base + 1.6),
        ],
        walls=[
            cuboid(18.0, 18.4, -20.0, -8.0, base, base + 2.4),  # 建筑外墙
            cuboid(-6.0, 6.0, 9.0, 9.4, base, base + 2.2),      # 侧向墙
        ],
        max_range=45.0,
    )
    write_pcd(os.path.join(output_dir, "scenario_02_flat_urban.pcd"), scene)

    # ── 场景 3：8° 上坡 + 坡面目标 ─────────────────────────────
    slope_deg = 8.0
    slope = (math.tan(math.radians(slope_deg)), 0.0, base)

    def on_slope(x):
        return base + math.tan(math.radians(slope_deg)) * x

    scene = build_scene(
        "scenario_03_slope_8deg",
        slope,
        boxes=[
            cuboid(9.0, 11.0, -1.5, 1.0, on_slope(10.0), on_slope(10.0) + 1.5),
            cuboid(20.0, 21.0, 4.0, 6.0, on_slope(20.5), on_slope(20.5) + 1.2),
        ],
        walls=[
            cuboid(28.0, 28.4, -14.0, -4.0, on_slope(28.0), on_slope(28.0) + 2.5),
        ],
        max_range=38.0,
    )
    write_pcd(os.path.join(output_dir, "scenario_03_slope_8deg.pcd"), scene)

    # ── 场景 4：10° 下坡（负坡）+ 目标 ────────────────────────
    downhill_deg = 10.0
    downhill = (-math.tan(math.radians(downhill_deg)), 0.0, base)

    def on_downhill(x):
        return base - math.tan(math.radians(downhill_deg)) * x

    scene = build_scene(
        "scenario_04_slope_downhill_10deg",
        downhill,
        boxes=[
            cuboid(7.0, 9.4, -2.0, 0.6, on_downhill(8.2), on_downhill(8.2) + 1.5),
            cuboid(16.0, 17.4, 3.0, 5.0, on_downhill(16.7), on_downhill(16.7) + 1.3),
            cuboid(26.0, 27.0, -5.0, -3.5, on_downhill(26.5), on_downhill(26.5) + 1.7),
        ],
        walls=[],
        max_range=34.0,
    )
    write_pcd(os.path.join(output_dir, "scenario_04_slope_downhill_10deg.pcd"), scene)


if __name__ == "__main__":
    main()
