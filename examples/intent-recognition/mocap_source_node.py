import os
import time

import numpy as np
from dora_intent_recognition.contract import PersonPose, build_metadata, persons_to_arrow


def make_mocap_person(
    pose_kind: str,
    *,
    center_x_m: float = 1.60,
    base_y_m: float = 0.0,
    person_conf: float = 0.96,
    kpt_conf: float = 0.95,
    person_index: int = 0,
) -> PersonPose:
    """Synthesize a physically scaled COCO-17 human skeleton in mocap_world (meters, y-up)."""
    # Standing human baseline (approx 1.72 m tall, shoulder width 0.42 m)
    pts = np.array(
        [
            [center_x_m, base_y_m + 1.62],  # 0 nose
            [center_x_m - 0.03, base_y_m + 1.65],  # 1 left_eye
            [center_x_m + 0.03, base_y_m + 1.65],  # 2 right_eye
            [center_x_m - 0.07, base_y_m + 1.63],  # 3 left_ear
            [center_x_m + 0.07, base_y_m + 1.63],  # 4 right_ear
            [center_x_m - 0.21, base_y_m + 1.42],  # 5 left_shoulder
            [center_x_m + 0.21, base_y_m + 1.42],  # 6 right_shoulder
            [center_x_m - 0.25, base_y_m + 1.15],  # 7 left_elbow
            [center_x_m + 0.25, base_y_m + 1.15],  # 8 right_elbow
            [center_x_m - 0.23, base_y_m + 0.90],  # 9 left_wrist
            [center_x_m + 0.23, base_y_m + 0.90],  # 10 right_wrist
            [center_x_m - 0.14, base_y_m + 0.95],  # 11 left_hip
            [center_x_m + 0.14, base_y_m + 0.95],  # 12 right_hip
            [center_x_m - 0.15, base_y_m + 0.50],  # 13 left_knee
            [center_x_m + 0.15, base_y_m + 0.50],  # 14 right_knee
            [center_x_m - 0.15, base_y_m + 0.05],  # 15 left_ankle
            [center_x_m + 0.15, base_y_m + 0.05],  # 16 right_ankle
        ],
        dtype=np.float32,
    )
    confs = np.full(17, kpt_conf, dtype=np.float32)

    if pose_kind == "stop_signal":
        # Operator raises right hand clearly above head/shoulder to request immediate pause
        pts[8] = [center_x_m + 0.26, base_y_m + 1.56]  # right_elbow
        pts[10] = [center_x_m + 0.24, base_y_m + 1.82]  # right_wrist
    elif pose_kind == "handover_reach":
        # Operator extends left arm horizontally toward robot handoff zone
        pts[7] = [center_x_m - 0.48, base_y_m + 1.38]  # left_elbow
        pts[9] = [center_x_m - 0.78, base_y_m + 1.36]  # left_wrist
    elif pose_kind == "approaching_workspace":
        # Operator steps close to the robot workspace origin (0, 0)
        shift = 0.65 - center_x_m
        pts[:, 0] += shift
    elif pose_kind == "low_confidence":
        # Heavy occlusion: only 3 joints above confidence threshold
        confs[:] = 0.12
        confs[[0, 5, 6]] = 0.42
        person_conf = 0.40
    elif pose_kind != "idle":
        raise ValueError(f"Unknown mocap pose_kind: {pose_kind}")

    bbox = np.array(
        [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()],
        dtype=np.float32,
    )
    valid_count = int(np.count_nonzero(confs >= 0.30))
    return PersonPose(
        person_index=person_index,
        bbox_xyxy=bbox,
        person_conf=float(person_conf),
        keypoints_xy=pts,
        keypoints_conf=confs,
        valid_keypoint_count=valid_count,
        mean_keypoint_conf=float(confs.mean()),
    )


DEFAULT_HRC_SCENARIO = [
    ("step1_standby_idle", "idle", 1.80, "ok", ""),
    ("step2_operator_approaches", "approaching_workspace", 0.65, "ok", ""),
    ("step3_handover_reach", "handover_reach", 1.55, "ok", ""),
    ("step4_raise_hand_pause", "stop_signal", 1.55, "ok", ""),
    ("step5_resume_handover", "handover_reach", 1.50, "ok", ""),
    ("step6_return_idle", "idle", 1.85, "ok", ""),
    ("step7_occluded_low_conf", "low_confidence", 1.60, "low_confidence", "mocap_marker_occlusion"),
    ("step8_operator_left", "missing", 0.0, "missing", "no_person_in_mocap_volume"),
]


def main() -> None:
    from dora import Node

    node = Node()
    frame_interval_s = float(os.environ.get("O38_FRAME_INTERVAL_S", "0.05"))
    for seq, (label, pose_kind, x_m, validity, reason) in enumerate(DEFAULT_HRC_SCENARIO, start=1):
        persons = [] if pose_kind == "missing" else [make_mocap_person(pose_kind, center_x_m=x_m)]
        metadata = build_metadata(
            frame_id="mocap_world",
            stamp_ns=time.time_ns(),
            header_seq=seq,
            source="mocap_body_tracker",
            validity=validity,
            reason=reason,
            extra={
                "scenario_step": label,
                "scenario_name": "mocap_hrc_acceptance",
                "expected_behavior": pose_kind,
                "y_up": True,
                "robot_x_m": 0.0,
                "robot_y_m": 1.10,
                "person_count": len(persons),
            },
        )
        node.send_output("keypoints", persons_to_arrow(persons), metadata)
        time.sleep(frame_interval_s)
    time.sleep(float(os.environ.get("O38_FLUSH_DELAY", "0.4")))


if __name__ == "__main__":
    main()
