#!/usr/bin/env python3
"""生成 O-10 包围盒节点的离线点簇场景。

输出文本点簇：每行 "x y z cluster"（米 / 米 / 米 / 簇编号），与 obstacle_bbox
的输入格式（euclidean_cluster 的 clustered_pointcloud）语义一致。

点云是合成的：每个目标只采样朝向传感器（原点）的立面，模拟单帧雷达打到车体 /
墙面上的分布；采样间距随距离线性增大（等价于固定角分辨率），因此远目标天然稀疏，
与真实点云"近密远疏、只能看到朝向自己的那几面"的性质一致。

用法：
    python generate_scenarios.py            # 重新生成 4 个场景文件
"""

from __future__ import annotations

import math
import pathlib
import random
from dataclasses import dataclass

# 模拟的雷达角分辨率（弧度）与最小采样间距（米）。
ANGULAR_RESOLUTION = 0.006
MIN_SPACING = 0.07
MAX_POINTS_PER_SCENE = 60000


@dataclass
class Box:
    cluster_id: int
    name: str
    center: tuple[float, float]  # 底面中心（地面 z = 0）
    length: float
    width: float
    height: float
    yaw_deg: float

    @property
    def yaw(self) -> float:
        return math.radians(self.yaw_deg)

    def to_world(self, u: float, v: float, z: float) -> tuple[float, float, float]:
        """盒坐标 (u 长边, v 短边, z 高度) → 世界坐标。"""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (self.center[0] + c * u - s * v, self.center[1] + s * u + c * v, z)

    def faces(self):
        """6 个面：法向（盒坐标）、面中心（盒坐标）、两条切向轴（盒坐标）与半长。"""
        half_l, half_w, half_h = 0.5 * self.length, 0.5 * self.width, 0.5 * self.height
        x_axis, y_axis, z_axis = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        return [
            (x_axis, (half_l, 0.0, half_h), y_axis, half_w, z_axis, half_h),
            ((-1.0, 0.0, 0.0), (-half_l, 0.0, half_h), y_axis, half_w, z_axis, half_h),
            (y_axis, (0.0, half_w, half_h), x_axis, half_l, z_axis, half_h),
            ((0.0, -1.0, 0.0), (0.0, -half_w, half_h), x_axis, half_l, z_axis, half_h),
            (z_axis, (0.0, 0.0, self.height), x_axis, half_l, y_axis, half_w),
            ((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), x_axis, half_l, y_axis, half_w),
        ]

    def _normal_world(self, normal) -> tuple[float, float, float]:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return (c * normal[0] - s * normal[1], s * normal[0] + c * normal[1], normal[2])

    def sample(self, sensor: tuple[float, float, float], angular: float, min_spacing: float):
        points = []
        for normal, face_center, tangent_a, half_a, tangent_b, half_b in self.faces():
            center_world = self.to_world(*face_center)
            normal_world = self._normal_world(normal)
            to_sensor = tuple(sensor[i] - center_world[i] for i in range(3))
            if sum(n * t for n, t in zip(normal_world, to_sensor)) <= 0.0:
                continue  # 背面不可见

            spacing = max(min_spacing, math.dist(sensor, center_world) * angular)
            steps_a = max(2, int(round(2.0 * half_a / spacing)) + 1)
            steps_b = max(2, int(round(2.0 * half_b / spacing)) + 1)
            for i in range(steps_a):
                a = -half_a + 2.0 * half_a * i / (steps_a - 1)
                for j in range(steps_b):
                    b = -half_b + 2.0 * half_b * j / (steps_b - 1)
                    u = face_center[0] + tangent_a[0] * a + tangent_b[0] * b
                    v = face_center[1] + tangent_a[1] * a + tangent_b[1] * b
                    z = face_center[2] + tangent_a[2] * a + tangent_b[2] * b
                    points.append(self.to_world(u, v, z))
        return points


def write_scene(path: pathlib.Path, boxes, extra_clusters, seed: int) -> int:
    rng = random.Random(seed)
    sensor = (0.0, 0.0, 0.0)
    rows = []
    for box in boxes:
        for x, y, z in box.sample(sensor, ANGULAR_RESOLUTION, MIN_SPACING):
            rows.append((x, y, z, box.cluster_id))
    for cluster_id, center, radius, count in extra_clusters:
        for _ in range(count):
            x = center[0] + rng.uniform(-radius, radius)
            y = center[1] + rng.uniform(-radius, radius)
            z = center[2] + rng.uniform(-0.1, 0.1)
            rows.append((x, y, z, cluster_id))

    if len(rows) > MAX_POINTS_PER_SCENE:
        raise SystemExit(f"{path.name}: {len(rows)} points exceed {MAX_POINTS_PER_SCENE}")

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# x y z cluster   (meters, meters, meters, 0-based cluster index)\n")
        for x, y, z, cluster_id in rows:
            handle.write(f"{x:.4f} {y:.4f} {z:.4f} {cluster_id}\n")
    return len(rows)


def main() -> None:
    here = pathlib.Path(__file__).resolve().parent

    scenarios = {
        "scenario_01_single_car.txt": (
            [Box(0, "car", (8.0, 2.0), 4.5, 1.9, 1.6, 30.0)],
            [],
        ),
        "scenario_02_multi_obstacles.txt": (
            [
                Box(0, "car_ahead", (12.0, 3.5), 4.5, 1.9, 1.6, 0.0),
                Box(1, "car_right", (20.0, -6.0), 4.4, 1.8, 1.55, 60.0),
                Box(2, "pedestrian", (6.5, 3.0), 0.6, 0.45, 1.75, 0.0),
                Box(3, "wall", (17.0, 6.5), 6.0, 0.4, 2.4, 10.0),
            ],
            [],
        ),
        "scenario_03_sparse_and_filter.txt": (
            [
                Box(0, "car", (13.0, 2.0), 4.5, 1.9, 1.6, 15.0),
                Box(1, "oversize_wall", (20.0, 9.0), 20.0, 0.4, 2.4, 0.0),
                Box(2, "far_sparse_box", (49.2, -3.0), 1.2, 0.4, 0.6, 0.0),
            ],
            [(3, (10.0, -4.0, 0.5), 0.15, 6)],
        ),
        "scenario_04_dense_clutter.txt": (
            [
                Box(0, "car_left", (7.5, -2.5), 4.5, 1.9, 1.6, 45.0),
                Box(1, "car_far", (16.0, 4.0), 4.6, 1.9, 1.6, 65.0),
                Box(2, "crate", (5.0, 2.2), 0.9, 0.85, 0.9, 20.0),
                Box(3, "pole", (10.0, -5.0), 0.3, 0.3, 2.5, 0.0),
            ],
            [],
        ),
    }

    for seed, (filename, (boxes, extras)) in enumerate(scenarios.items(), start=1):
        count = write_scene(here / filename, boxes, extras, seed)
        print(f"{filename}: {count} points")
        for box in boxes:
            print(
                f"    cluster {box.cluster_id:<2} {box.name:<14} "
                f"center=({box.center[0]:.2f}, {box.center[1]:.2f}) "
                f"l={box.length:.2f} w={box.width:.2f} h={box.height:.2f} "
                f"yaw={box.yaw_deg:.1f} deg"
            )


if __name__ == "__main__":
    main()
