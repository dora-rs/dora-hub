"""Encode and describe the O-38 intent Arrow schema."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import pyarrow as pa

from .contract import REQUIRED_METADATA_FIELDS

OPERATOR_ID = "O-38"
OPERATOR_NAME = "o38_intent_recognition"
SCHEMA_VERSION = "1.0.0"
DEFAULT_FRAME_ID = "camera_color_optical_frame"
INTENT_SCHEMA_TYPE = "cognition/v1/Intent"
DEFAULT_INTENT_CLASSES = ("idle", "handover_reach", "approaching_workspace", "stop_signal")
RESERVED_INTENT_CLASSES = ("none", "unknown")
INTENT_CLASSES = DEFAULT_INTENT_CLASSES + RESERVED_INTENT_CLASSES

PLANNER_ACTIONS = ("continue", "cooperate", "yield", "pause", "hold")

DEFAULT_CLASS_ACTIONS = {
    "idle": "continue",
    "withdraw": "continue",
    "none": "continue",
    "handover_reach": "cooperate",
    "offer_object": "cooperate",
    "approaching_workspace": "yield",
    "reach_shared_zone": "yield",
    "stop_signal": "pause",
    "stop_gesture": "pause",
    "unknown": "pause",
}
INTENT_TO_DEFAULT_ACTION = DEFAULT_CLASS_ACTIONS

UNITS = {
    "confidence": "dimensionless_0_1",
    "scores": "dimensionless_0_1",
    "stamp_ns": "ns",
    "window_s": "s",
    "distance": "m",
    "velocity": "m/s",
}


@dataclass(frozen=True)
class IntentPrediction:
    """An intent label, planner action, and model evidence."""

    intent_class: str
    confidence: float
    planner_action: str
    model_name: str
    model_version: str
    scores: tuple[float, ...] = ()
    window_start_ns: int = 0
    primary_person_index: int = -1
    evidence: str = ""

    def __post_init__(self) -> None:
        """Normalize sequence scores to the immutable canonical tuple."""
        if not isinstance(self.scores, tuple):
            object.__setattr__(self, "scores", tuple(float(score) for score in self.scores))

    @property
    def intent(self) -> str:
        """Return intent_class for backward compatibility."""
        return self.intent_class


INTENT_ARROW_TYPE = pa.struct(
    [
        ("intent_class", pa.string()),
        ("confidence", pa.float32()),
        ("scores", pa.list_(pa.float32())),
        ("window_start_ns", pa.int64()),
        ("planner_action", pa.string()),
        ("model_name", pa.string()),
        ("model_version", pa.string()),
        ("primary_person_index", pa.int32()),
        ("evidence", pa.string()),
    ]
)


def intent_to_arrow(
    prediction: IntentPrediction, allowed_classes: Sequence[str] | None = None
) -> pa.Array:
    """Encode a validated intent prediction as a single Arrow record."""
    label = prediction.intent_class
    if not isinstance(label, str) or not label.strip():
        raise ValueError("intent_class must be a non-empty string")
    if allowed_classes is not None and label not in (
        set(allowed_classes) | set(RESERVED_INTENT_CLASSES)
    ):
        raise ValueError(f"Unsupported intent class: {label}")
    if prediction.planner_action not in PLANNER_ACTIONS:
        raise ValueError(f"Unsupported planner action: {prediction.planner_action}")
    if isinstance(prediction.confidence, bool) or not isinstance(prediction.confidence, Real):
        raise ValueError("confidence must be a finite number in [0, 1]")
    confidence = float(prediction.confidence)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be in [0, 1], got {confidence}")
    if allowed_classes is not None and len(prediction.scores) != len(allowed_classes):
        raise ValueError("scores length must match allowed_classes")
    scores = []
    for score in prediction.scores:
        if isinstance(score, bool) or not isinstance(score, Real):
            raise ValueError("scores must contain finite numbers in [0, 1]")
        score = float(score)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("scores must contain finite numbers in [0, 1]")
        scores.append(score)
    stamp = prediction.window_start_ns
    if isinstance(stamp, bool) or not isinstance(stamp, int) or stamp < 0:
        raise ValueError("window_start_ns must be a non-negative integer")
    return pa.array(
        [
            {
                "intent_class": label,
                "confidence": confidence,
                "scores": scores,
                "window_start_ns": stamp,
                "planner_action": prediction.planner_action,
                "model_name": prediction.model_name,
                "model_version": prediction.model_version,
                "primary_person_index": int(prediction.primary_person_index),
                "evidence": prediction.evidence,
            }
        ],
        type=INTENT_ARROW_TYPE,
    )


def arrow_to_intent(arr: pa.Array) -> IntentPrediction:
    """Decode a single Arrow intent record."""
    rows = arr.to_pylist()
    if len(rows) != 1:
        raise ValueError(f"Expected single intent record, got {len(rows)}")
    row = rows[0]
    return IntentPrediction(
        intent_class=str(row["intent_class"]),
        confidence=float(row["confidence"]),
        planner_action=str(row["planner_action"]),
        model_name=str(row["model_name"]),
        model_version=str(row["model_version"]),
        scores=tuple(float(score) for score in row["scores"]),
        window_start_ns=int(row["window_start_ns"]),
        primary_person_index=int(row["primary_person_index"]),
        evidence=str(row["evidence"]),
    )


def describe_io_schema(
    classes: Sequence[str] | None = None, keypoint_frame: str = DEFAULT_FRAME_ID
) -> dict:
    """Describe intent ports, wire types, metadata, and validity values."""
    return {
        "operator_id": OPERATOR_ID,
        "operator_name": OPERATOR_NAME,
        "schema_version": SCHEMA_VERSION,
        "schema_type": INTENT_SCHEMA_TYPE,
        "intent_classes": list(classes or DEFAULT_INTENT_CLASSES),
        "reserved_classes": list(RESERVED_INTENT_CLASSES),
        "keypoint_frame": keypoint_frame,
        "inputs": {
            "keypoints": {
                "description": (
                    "COCO-17 human keypoints from O-39 or body mocap system"
                ),
                "compatible_operator": "O-39",
                "supported_frames": [
                    "camera_color_optical_frame",
                    "mocap_world",
                    "base_link",
                    "map",
                ],
            },
            "model_switch": {
                "description": (
                    "Optional model name or JSON/Arrow object with model_name and optional params"
                )
            },
        },
        "outputs": {
            "intent": {
                "type": INTENT_SCHEMA_TYPE,
                "arrow_type": str(INTENT_ARROW_TYPE),
                "intent_classes": list(classes or DEFAULT_INTENT_CLASSES),
                "planner_actions": list(PLANNER_ACTIONS),
                "required_metadata": list(REQUIRED_METADATA_FIELDS),
            }
        },
        "units": UNITS,
        "validity": {
            "ok": "Intent recognized with confidence above threshold",
            "missing": "No human keypoints available upstream",
            "stale": "Upstream keypoints are stale",
            "unpaired": "Upstream keypoints are unpaired",
            "low_confidence": "Upstream pose or intent confidence is below threshold",
            "rejected": "Upstream data or model prediction was rejected",
        },
    }
