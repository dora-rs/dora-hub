"""Coordinate frame dictionary and SI unit conventions (SOW 4.2)."""

from __future__ import annotations

SI_UNITS: dict[str, str] = {
    "length": "m",
    "angle": "rad",
    "time": "s",
    "force": "N",
    "torque": "N*m",
}

# Canonical frame dictionary aligned with REP-103/105, DORA_NAV, and O-02.
FRAME_DICTIONARY: dict[str, dict[str, str]] = {
    "map": {"convention": "FLU", "description": "Global fixed map frame (X-fwd, Y-left, Z-up)"},
    "odom": {"convention": "FLU", "description": "Continuous odometry frame (X-fwd, Y-left, Z-up)"},
    "base_link": {
        "convention": "FLU",
        "description": "Robot base body frame (X-fwd, Y-left, Z-up)",
    },
    "base_footprint": {"convention": "FLU", "description": "Ground projection of base_link"},
    "lidar_link": {
        "convention": "FLU",
        "description": "3D LiDAR sensor frame (X-fwd, Y-left, Z-up)",
    },
    "laser_frame": {"convention": "FLU", "description": "2D LaserScan frame (X-fwd, Y-left, Z-up)"},
    "imu_link": {"convention": "FLU", "description": "IMU sensor frame"},
    "camera_link": {
        "convention": "FLU",
        "description": "Camera housing frame (X-fwd, Y-left, Z-up)",
    },
    "camera_color_optical_frame": {
        "convention": "RDF",
        "description": "RGB camera optical frame (X-right, Y-down, Z-forward)",
    },
    "camera_depth_optical_frame": {
        "convention": "RDF",
        "description": "Depth camera optical frame (X-right, Y-down, Z-forward)",
    },
    "mocap_world": {
        "convention": "FLU",
        "description": "Motion-capture global world frame (X-fwd, Y-left, Z-up)",
    },
    "human_frame": {
        "convention": "FLU",
        "description": "Collaborating human operator reference frame",
    },
}


def is_known_frame(frame_id: str) -> bool:
    """Return True if frame_id is defined in the canonical frame dictionary."""
    return frame_id in FRAME_DICTIONARY
