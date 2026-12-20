"""Standalone SOW metadata headers and COCO-17 Arrow keypoint contracts."""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import yaml

STANDARD_FRAMES = frozenset(
    {
        "camera_color_optical_frame",
        "camera_depth_optical_frame",
        "lidar_frame",
        "imu_link",
        "base_link",
        "odom",
        "map",
        "arm_base_link",
        "mocap_world",
    }
)
VALIDITY_VALUES = ("ok", "missing", "stale", "unpaired", "low_confidence", "rejected")
REQUIRED_METADATA_FIELDS = (
    "frame_id",
    "child_frame",
    "stamp_ns",
    "header_seq",
    "source",
    "validity",
    "reason",
)


def load_frame_dictionary(path: str | Path | None = None) -> set[str]:
    """Load custom YAML frames or return the standard SOW frame set."""
    if path is None:
        return set(STANDARD_FRAMES)
    with Path(path).open(encoding="utf-8") as stream:
        return set(yaml.safe_load(stream)["frames"])


def build_metadata(
    frame_id: str,
    stamp_ns: int,
    header_seq: int,
    source: str,
    validity: str = "ok",
    reason: str = "",
    child_frame: str = "",
    validate_frame: bool = True,
    known_frames: set[str] | None = None,
    extra: dict | None = None,
) -> dict[str, str | int | float | bool]:
    """Build a validated SOW header with supported scalar extras."""
    metadata = dict(
        zip(
            REQUIRED_METADATA_FIELDS,
            (frame_id, child_frame, stamp_ns, header_seq, source, validity, reason),
        )
    )
    _, errors = validate_metadata(
        metadata,
        known_frames if validate_frame else {frame_id} if isinstance(frame_id, str) else set(),
    )
    if errors:
        raise ValueError(", ".join(errors))
    for key, value in (extra or {}).items():
        if isinstance(value, np.generic):
            value = value.item()
        if (
            isinstance(key, str)
            and key not in metadata
            and isinstance(value, (str, int, float, bool))
        ):
            metadata[key] = value
    return metadata


def extract_upstream_header(
    in_metadata: dict | None,
    default_frame_id: str,
    fallback_seq: int,
) -> dict:
    """Extract upstream fields while preserving missing timestamp provenance."""
    metadata = in_metadata if isinstance(in_metadata, dict) else {}
    stamp = metadata.get("stamp_ns")
    return {
        "stamp_ns": time.time_ns() if stamp is None else stamp,
        "stamp_missing": stamp is None or metadata.get("stamp_missing") is True,
        "frame_id": metadata.get("frame_id", default_frame_id),
        "header_seq": metadata.get("header_seq", fallback_seq),
        "validity": metadata.get("validity", "ok"),
        "reason": metadata.get("reason", ""),
    }


def validate_metadata(
    metadata: dict,
    known_frames: set[str] | None = None,
) -> tuple[bool, list[str]]:
    """Validate required SOW header fields and return any errors."""
    frames = load_frame_dictionary() if known_frames is None else known_frames
    errors = []
    for key in REQUIRED_METADATA_FIELDS:
        if key not in metadata:
            errors.append(f"{key}: required")
            continue
        value = metadata[key]
        if key in ("stamp_ns", "header_seq"):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                errors.append(f"{key}: expected non-negative integer")
            continue
        if not isinstance(value, str):
            errors.append(f"{key}: expected string")
            continue
        if key == "frame_id" and (not value.strip() or value not in frames):
            errors.append("frame_id: unknown or empty frame")
        if key == "source" and not value.strip():
            errors.append("source: cannot be empty")
        if key == "validity" and value not in VALIDITY_VALUES:
            errors.append("validity: unknown value")
        if key == "reason" and metadata.get("validity", "ok") != "ok" and not value.strip():
            errors.append("reason: required for non-ok validity")
    return not errors, errors


COCO17_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


@dataclass
class PersonPose:
    """One person's COCO-17 keypoints and detection confidence."""

    person_index: int
    bbox_xyxy: np.ndarray
    person_conf: float
    keypoints_xy: np.ndarray
    keypoints_conf: np.ndarray
    valid_keypoint_count: int
    mean_keypoint_conf: float


KEYPOINTS_ARROW_TYPE = pa.struct(
    [
        ("person_index", pa.int32()),
        ("bbox_xyxy", pa.list_(pa.float32(), 4)),
        ("person_conf", pa.float32()),
        ("keypoints_x", pa.list_(pa.float32(), 17)),
        ("keypoints_y", pa.list_(pa.float32(), 17)),
        ("keypoints_conf", pa.list_(pa.float32(), 17)),
        ("valid_keypoint_count", pa.int32()),
        ("mean_keypoint_conf", pa.float32()),
    ]
)


def persons_to_arrow(persons: list[PersonPose]) -> pa.Array:
    """Encode person poses using the COCO-17 Arrow wire schema."""
    return pa.array(
        [
            {
                "person_index": person.person_index,
                "bbox_xyxy": person.bbox_xyxy.tolist(),
                "person_conf": person.person_conf,
                "keypoints_x": person.keypoints_xy[:, 0].tolist(),
                "keypoints_y": person.keypoints_xy[:, 1].tolist(),
                "keypoints_conf": person.keypoints_conf.tolist(),
                "valid_keypoint_count": person.valid_keypoint_count,
                "mean_keypoint_conf": person.mean_keypoint_conf,
            }
            for person in persons
        ],
        type=KEYPOINTS_ARROW_TYPE,
    )


def arrow_to_persons(arr: pa.Array) -> list[PersonPose]:
    """Decode COCO-17 Arrow records into person poses."""
    return [
        PersonPose(
            row["person_index"],
            np.asarray(row["bbox_xyxy"], dtype=np.float32),
            row["person_conf"],
            np.asarray([row["keypoints_x"], row["keypoints_y"]], dtype=np.float32).T.copy(),
            np.asarray(row["keypoints_conf"], dtype=np.float32),
            row["valid_keypoint_count"],
            row["mean_keypoint_conf"],
        )
        for row in arr.to_pylist()
    ]


__all__ = [
    "COCO17_KEYPOINT_NAMES",
    "KEYPOINTS_ARROW_TYPE",
    "REQUIRED_METADATA_FIELDS",
    "STANDARD_FRAMES",
    "VALIDITY_VALUES",
    "PersonPose",
    "arrow_to_persons",
    "build_metadata",
    "extract_upstream_header",
    "load_frame_dictionary",
    "persons_to_arrow",
    "validate_metadata",
]
