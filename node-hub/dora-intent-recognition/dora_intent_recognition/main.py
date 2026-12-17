"""Process keypoint events and run the O-38 Dora node."""

import json
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace
from numbers import Real
from pathlib import Path

import pyarrow as pa
import yaml

from . import models as _builtin_models  # noqa: F401 - register built-ins
from .contract import (
    arrow_to_persons,
    build_metadata,
    extract_upstream_header,
    load_frame_dictionary,
    validate_metadata,
)
from .registry import (
    DEFAULT_REGISTRY,
    BaseIntentModel,
    IntentModelRegistry,
    create_intent_model,
)
from .schema import (
    DEFAULT_CLASS_ACTIONS,
    DEFAULT_FRAME_ID,
    DEFAULT_INTENT_CLASSES,
    INTENT_SCHEMA_TYPE,
    OPERATOR_ID,
    OPERATOR_NAME,
    PLANNER_ACTIONS,
    RESERVED_INTENT_CLASSES,
    SCHEMA_VERSION,
    IntentPrediction,
    intent_to_arrow,
)
from .worker import IntentWorkerThread


def _validate_max_age_ms(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or value < 0:
        raise ValueError("max_age_ms must be a finite non-negative number")
    try:
        age = float(value)
    except OverflowError as error:
        raise ValueError("max_age_ms must be a finite non-negative number") from error
    if not math.isfinite(age):
        raise ValueError("max_age_ms must be a finite non-negative number")
    return age


class O38IntentProcessor:
    """SOW O-38 Human Action Intent Recognition processor with pluggable model registry."""

    def __init__(
        self,
        config: dict,
        model: BaseIntentModel | None = None,
        registry: IntentModelRegistry = DEFAULT_REGISTRY,
        clock_ns: Callable[[], int] = time.time_ns,
    ):
        """Initialize the processor configuration and state."""
        self.config = dict(config)
        self.registry = registry
        self.max_age_ms = _validate_max_age_ms(config.get("max_age_ms", 0.0))
        self.clock_ns = clock_ns
        self.known_frames = load_frame_dictionary()
        self.keypoint_frame = self.config.get(
            "keypoint_frame", self.config.get("frame_id", DEFAULT_FRAME_ID)
        )
        if not isinstance(self.keypoint_frame, str) or self.keypoint_frame not in self.known_frames:
            raise ValueError(f"Unknown O-38 keypoint_frame: {self.keypoint_frame}")
        self.frame_id = self.keypoint_frame
        self.classes = self.config.get("classes", DEFAULT_INTENT_CLASSES)
        if (
            not isinstance(self.classes, Sequence)
            or isinstance(self.classes, str)
            or not self.classes
            or any(not isinstance(c, str) or not c.strip() for c in self.classes)
            or len(set(self.classes)) != len(self.classes)
            or set(self.classes) & set(RESERVED_INTENT_CLASSES)
        ):
            raise ValueError("classes must be unique non-empty non-reserved strings")
        self.classes = list(self.classes)
        threshold = self.config.get(
            "confidence_threshold", self.config.get("low_conf_intent_threshold", 0.55)
        )
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not math.isfinite(float(threshold))
            or not 0 <= threshold <= 1
        ):
            raise ValueError("confidence_threshold must be finite and in [0, 1]")
        self.confidence_threshold = float(threshold)
        self.low_conf_intent_threshold = self.confidence_threshold
        window = self.config.get("window_s", 1.0)
        if (
            isinstance(window, bool)
            or not isinstance(window, Real)
            or not math.isfinite(float(window))
            or window < 0
        ):
            raise ValueError("window_s must be finite and non-negative")
        self.window_s = float(window)
        self._window_stamps_ns: deque[int] = deque()
        self.workspace = self.config.get("workspace")
        if self.workspace is not None:
            if not isinstance(self.workspace, dict):
                raise ValueError("workspace must be a mapping")
            for axis in ("x", "y"):
                lo, hi = self.workspace.get(f"{axis}_min"), self.workspace.get(f"{axis}_max")
                if (
                    any(
                        isinstance(value, bool)
                        or not isinstance(value, Real)
                        or not math.isfinite(float(value))
                        for value in (lo, hi)
                    )
                    or lo >= hi
                ):
                    raise ValueError(f"workspace {axis}_min must be less than {axis}_max")
            if ("z_min" in self.workspace) != ("z_max" in self.workspace):
                raise ValueError("workspace z_min and z_max must be specified together")
            if "z_min" in self.workspace and (
                any(
                    isinstance(self.workspace[key], bool)
                    or not isinstance(self.workspace[key], Real)
                    or not math.isfinite(float(self.workspace[key]))
                    for key in ("z_min", "z_max")
                )
                or self.workspace["z_min"] >= self.workspace["z_max"]
            ):
                raise ValueError("workspace z_min must be less than z_max")
        self.class_actions = {**DEFAULT_CLASS_ACTIONS, **self.config.get("class_actions", {})}
        if any(action not in PLANNER_ACTIONS for action in self.class_actions.values()):
            raise ValueError("class_actions values must be supported planner actions")
        self.low_conf_action = str(self.config.get("low_conf_action", "pause"))
        self.missing_action = str(self.config.get("missing_action", "continue"))
        self.rejected_action = str(self.config.get("rejected_action", "pause"))
        for key in ("low_conf_action", "missing_action", "rejected_action"):
            if getattr(self, key) not in PLANNER_ACTIONS:
                raise ValueError(f"{key} must be a supported planner action")
        self.seq = 0

        if model is None:
            self.switch_model(self.config.get("model_name", "rule_based"))
        else:
            self.model = model
            self.model.classes = list(self.classes)

    def switch_model(self, model_name: str, params: dict | None = None) -> None:
        """Hot-swap the intent model while preserving the input and output schemas."""
        if params is None:
            all_params = self.config.get("model_params") or {}
            params = (
                all_params.get(model_name.strip().lower()) if isinstance(model_name, str) else None
            )
        if params is not None and not isinstance(params, dict):
            raise TypeError("Intent model params must be a dictionary")
        all_params = dict(params or {})
        classes = all_params.get("classes")
        if classes is not None and (
            not isinstance(classes, Sequence)
            or isinstance(classes, str)
            or list(classes) != self.classes
        ):
            raise ValueError("model switch params.classes must match processor classes and order")
        all_params["classes"] = list(self.classes)
        for key, value in (
            ("workspace", self.workspace),
            ("class_actions", self.class_actions),
            ("window_s", self.window_s),
            ("keypoint_frame", self.keypoint_frame),
            ("low_conf_action", self.low_conf_action),
        ):
            all_params.setdefault(key, value)
        new_model = create_intent_model(model_name, params=all_params, registry=self.registry)
        if hasattr(new_model, "classes") and list(new_model.classes) != self.classes:
            raise ValueError("model classes must match processor classes and order")
        new_model.classes = list(self.classes)
        self._window_stamps_ns.clear()
        self.model = new_model

    def process_model_switch(self, payload) -> None:
        """Switch from a name, a JSON object, or a single Arrow value."""
        if isinstance(payload, (pa.Array, pa.ChunkedArray)):
            if pa.types.is_uint8(payload.type):
                payload = bytes(payload.to_pylist())
            elif len(payload) != 1:
                raise ValueError("model_switch requires exactly one Arrow value")
            else:
                payload = payload[0].as_py()
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8")
        if isinstance(payload, str):
            payload = payload.strip()
            if payload.startswith(("{", '"', "[")):
                payload = json.loads(payload)
        if isinstance(payload, str):
            self.switch_model(payload)
            return
        if not isinstance(payload, dict):
            raise ValueError(
                "model_switch requires a model name or an object with model_name "
                "and optional params"
            )
        model_name = payload.get("model_name", payload.get("name"))
        if not isinstance(model_name, str):
            raise ValueError("model_switch object requires a string model_name")
        self.switch_model(model_name, payload.get("params", payload.get("kwargs")))

    def process_keypoints_event(self, arrow_array, in_metadata) -> tuple[pa.Array, dict]:
        """Recognize intent and emit an Arrow prediction with SOW metadata."""
        start = time.perf_counter()
        self.seq += 1
        raw_meta = in_metadata if isinstance(in_metadata, dict) else {}
        _, errors = validate_metadata(raw_meta, self.known_frames)
        header = extract_upstream_header(raw_meta, self.keypoint_frame, self.seq)

        validity, reason = header["validity"], header["reason"]
        stamp_missing = header["stamp_missing"]
        if errors:
            validity = "rejected"
            reason = "invalid_upstream_header: " + ", ".join(errors)
            for error in errors:
                field = error.split(":", 1)[0]
                if field == "frame_id":
                    header[field] = self.frame_id
                if field == "stamp_ns":
                    header[field] = time.time_ns()
                    stamp_missing = True
                if field == "header_seq":
                    header[field] = self.seq
        window_start_ns = int(header["stamp_ns"])

        prediction = None
        output = None
        infer_ms = 0.0
        person_count = 0

        expired = (
            self.max_age_ms > 0.0
            and validity in ("ok", "low_confidence")
            and not stamp_missing
            and (now_ns := int(self.clock_ns())) - header["stamp_ns"] > self.max_age_ms * 1_000_000
        )
        if expired:
            age_ms = (now_ns - header["stamp_ns"]) / 1_000_000.0
            validity = "stale"
            reason = (
                f"keypoints_timestamp_expired(age_ms={age_ms:.1f} > "
                f"max_age_ms={self.max_age_ms:.1f})"
            )

        if validity in ("missing", "stale", "unpaired", "rejected"):
            self._window_stamps_ns.clear()
        if validity in ("missing", "stale", "unpaired"):
            prediction = IntentPrediction(
                intent_class=("unknown" if self.model.model_name == "placeholder" else "none"),
                confidence=0.0,
                planner_action=(
                    self.low_conf_action
                    if self.model.model_name == "placeholder"
                    else self.missing_action
                    if validity == "missing"
                    else self.low_conf_action
                ),
                model_name=self.model.model_name,
                model_version=self.model.model_version,
                primary_person_index=-1,
                scores=tuple(0.0 for _ in self.classes),
                window_start_ns=window_start_ns,
                evidence=reason if expired else f"upstream_{validity}: {reason}",
            )
        elif validity != "rejected":
            # Upstream validity is "ok" or "low_confidence": parse keypoints & run intent model
            try:
                persons = arrow_to_persons(arrow_array)
                person_count = len(persons)
            except Exception as error:
                validity = "rejected"
                reason = f"keypoints_decode_failed: {type(error).__name__}: {error}"
            else:
                stamp = int(header["stamp_ns"])
                window_ns = int(round(self.window_s * 1_000_000_000))
                active_window_start = stamp
                if self._window_stamps_ns and stamp >= self._window_stamps_ns[-1]:
                    for candidate_stamp in self._window_stamps_ns:
                        if stamp - candidate_stamp <= window_ns:
                            active_window_start = candidate_stamp
                            break
                context = {
                    "frame_id": header["frame_id"],
                    "classes": self.classes,
                    "workspace": self.workspace,
                    "window_s": self.window_s,
                    "window_start_ns": active_window_start,
                    "keypoint_frame": self.keypoint_frame,
                    "stamp_ns": header["stamp_ns"],
                    "image_height": raw_meta.get("image_height", raw_meta.get("height")),
                    "image_width": raw_meta.get("image_width", raw_meta.get("width")),
                    "y_up": raw_meta.get(
                        "y_up", header["frame_id"] in ("mocap_world", "base_link", "map")
                    ),
                    "robot_xy": (
                        (raw_meta["robot_x_m"], raw_meta["robot_y_m"])
                        if "robot_x_m" in raw_meta and "robot_y_m" in raw_meta
                        else None
                    ),
                }
                try:
                    t0 = time.perf_counter()
                    prediction = self.model.predict(persons, context=context)
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                except Exception as error:
                    validity = "rejected"
                    reason = f"intent_model_failed: {type(error).__name__}: {error}"
                else:
                    try:
                        if not isinstance(prediction, IntentPrediction):
                            raise ValueError("expected an IntentPrediction")
                        if (
                            not isinstance(prediction.intent_class, str)
                            or not prediction.intent_class.strip()
                            or prediction.intent_class
                            not in set(self.classes) | set(RESERVED_INTENT_CLASSES)
                        ):
                            raise ValueError(f"invalid intent_label: {prediction.intent_class!r}")
                        if (
                            not isinstance(prediction.planner_action, str)
                            or prediction.planner_action not in PLANNER_ACTIONS
                        ):
                            raise ValueError(
                                f"invalid recommended_action: {prediction.planner_action!r}"
                            )
                        confidence = prediction.confidence
                        if (
                            isinstance(confidence, bool)
                            or not isinstance(confidence, Real)
                            or not math.isfinite(float(confidence))
                            or not 0.0 <= confidence <= 1.0
                        ):
                            raise ValueError(
                                f"confidence must be finite and in [0, 1], got {confidence!r}"
                            )
                        scores = prediction.scores
                        if not scores:
                            scores = tuple(
                                float(confidence) if c == prediction.intent_class else 0.0
                                for c in self.classes
                            )
                            prediction = replace(prediction, scores=scores)
                        if len(scores) != len(self.classes) or any(
                            isinstance(v, bool)
                            or not isinstance(v, Real)
                            or not math.isfinite(float(v))
                            or not 0 <= v <= 1
                            for v in scores
                        ):
                            raise ValueError(
                                "scores must be finite [0, 1] values aligned with classes"
                            )
                        if (
                            isinstance(prediction.window_start_ns, bool)
                            or not isinstance(prediction.window_start_ns, int)
                            or prediction.window_start_ns < 0
                        ):
                            raise ValueError("window_start_ns must be a non-negative integer")
                        prediction = replace(
                            prediction,
                            window_start_ns=prediction.window_start_ns or active_window_start,
                        )
                        if not persons or prediction.intent_class == "none":
                            validity, reason = "missing", "no_person_keypoints"
                            prediction = replace(
                                prediction,
                                intent_class=(
                                    "unknown" if self.model.model_name == "placeholder" else "none"
                                ),
                                confidence=0.0,
                                planner_action=(
                                    self.low_conf_action
                                    if self.model.model_name == "placeholder"
                                    else self.missing_action
                                ),
                                scores=tuple(0.0 for _ in self.classes),
                                window_start_ns=window_start_ns,
                            )
                        elif prediction.intent_class == "unknown":
                            validity = "low_confidence"
                            reason = (
                                prediction.evidence
                                if prediction.evidence.startswith("unmapped_intent_role")
                                else "placeholder_or_unknown_intent"
                            )
                            prediction = replace(
                                prediction,
                                confidence=0.0,
                                scores=tuple(0.0 for _ in self.classes),
                                planner_action=self.low_conf_action,
                            )
                        elif validity == "low_confidence":
                            reason = (
                                f"upstream_low_confidence({reason}); "
                                f"intent={prediction.intent_class}"
                            )
                            capped = min(
                                float(confidence), max(0.0, self.confidence_threshold - 0.01)
                            )
                            prediction = replace(
                                prediction,
                                confidence=capped,
                                planner_action=self.low_conf_action,
                            )
                        elif confidence < self.confidence_threshold:
                            validity = "low_confidence"
                            reason = (
                                f"intent_confidence_below_threshold ({confidence:.3f} < "
                                f"{self.confidence_threshold:.3f})"
                            )
                            prediction = replace(prediction, planner_action=self.low_conf_action)
                        else:
                            reason = ""
                        if validity in ("ok", "low_confidence"):
                            stamps = self._window_stamps_ns
                            if stamps and stamp < stamps[-1]:
                                stamps.clear()
                            stamps.append(stamp)
                            while len(stamps) > 1 and stamp - stamps[0] > window_ns:
                                stamps.popleft()
                            prediction = replace(prediction, window_start_ns=stamps[0])
                        else:
                            self._window_stamps_ns.clear()
                            prediction = replace(prediction, window_start_ns=window_start_ns)
                        output = intent_to_arrow(prediction, self.classes)
                    except (TypeError, ValueError, OverflowError, pa.ArrowException) as error:
                        validity, reason = "rejected", f"invalid_model_prediction: {error}"
                        self._window_stamps_ns.clear()
                        prediction = IntentPrediction(
                            "unknown",
                            0.0,
                            "hold",
                            self.model.model_name,
                            self.model.model_version,
                            scores=tuple(0.0 for _ in self.classes),
                            window_start_ns=window_start_ns,
                            evidence=reason,
                        )

        if prediction is None:
            self._window_stamps_ns.clear()
            prediction = IntentPrediction(
                "unknown",
                0.0,
                self.rejected_action,
                self.model.model_name,
                self.model.model_version,
                scores=tuple(0.0 for _ in self.classes),
                window_start_ns=window_start_ns,
                evidence=reason,
            )
        if validity in ("rejected", "missing", "stale", "unpaired"):
            try:
                self.model.reset()
            except Exception as error:
                logging.getLogger(__name__).warning("Intent model reset failed: %s", error)
        total_ms = (time.perf_counter() - start) * 1000.0
        extra = {
            **{
                key: raw_meta[key]
                for key in ("scenario_step", "scenario_name", "expected_behavior")
                if key in raw_meta
            },
            "operator_id": OPERATOR_ID,
            "schema_version": SCHEMA_VERSION,
            "model_name": prediction.model_name,
            "model_version": prediction.model_version,
            "intent_class": prediction.intent_class,
            "intent": prediction.intent_class,
            "confidence": float(prediction.confidence),
            "window_start_ns": int(prediction.window_start_ns),
            "schema_type": INTENT_SCHEMA_TYPE,
            "classes": ",".join(self.classes),
            "planner_action": prediction.planner_action,
            "person_count": person_count,
            "infer_ms": infer_ms,
            "total_ms": total_ms,
            "stamp_missing": stamp_missing,
        }
        return output if output is not None else intent_to_arrow(prediction), build_metadata(
            header["frame_id"],
            header["stamp_ns"],
            header["header_seq"],
            OPERATOR_NAME,
            validity,
            reason,
            known_frames=self.known_frames,
            child_frame=raw_meta.get("child_frame", "") if not errors else "",
            extra=extra,
        )


def load_config(config_path=None):
    """Load YAML configuration and apply O-38 environment overrides."""
    path = Path(
        config_path or os.environ.get("O38_CONFIG") or Path(__file__).with_name("config.yaml")
    )
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "O38_MODEL_NAME" in os.environ:
        config["model_name"] = os.environ["O38_MODEL_NAME"]
    if os.environ.get("O38_FRAME_ID", "").strip():
        config["frame_id"] = os.environ["O38_FRAME_ID"]
        if not os.environ.get("O38_KEYPOINT_FRAME", "").strip():
            config["keypoint_frame"] = os.environ["O38_FRAME_ID"]
    if os.environ.get("O38_KEYPOINT_FRAME", "").strip():
        config["keypoint_frame"] = os.environ["O38_KEYPOINT_FRAME"]
    if raw_classes := os.environ.get("O38_CLASSES", "").strip():
        config["classes"] = (
            json.loads(raw_classes)
            if raw_classes.startswith("[")
            else [value.strip() for value in raw_classes.split(",") if value.strip()]
        )
    if "O38_WINDOW_S" in os.environ:
        config["window_s"] = float(os.environ["O38_WINDOW_S"])
    if "O38_LOW_CONF_THRESHOLD" in os.environ:
        config["low_conf_intent_threshold"] = float(os.environ["O38_LOW_CONF_THRESHOLD"])
        config["confidence_threshold"] = float(os.environ["O38_LOW_CONF_THRESHOLD"])
    if "O38_CONFIDENCE_THRESHOLD" in os.environ:
        config["confidence_threshold"] = float(os.environ["O38_CONFIDENCE_THRESHOLD"])
    if "O38_QUEUE_SIZE" in os.environ:
        config["queue_size"] = int(os.environ["O38_QUEUE_SIZE"])
    if "O38_MAX_AGE_MS" in os.environ:
        try:
            config["max_age_ms"] = float(os.environ["O38_MAX_AGE_MS"])
        except ValueError as error:
            raise ValueError("max_age_ms must be a finite non-negative number") from error
    config["max_age_ms"] = _validate_max_age_ms(config.get("max_age_ms", 0.0))
    if type(config.get("queue_size", 64)) is not int or config.get("queue_size", 64) <= 0:
        raise ValueError("queue_size must be a positive integer")
    return config


def main():
    """Run the Dora event loop until the keypoint stream closes."""
    from dora import Node

    node = Node()
    lock = threading.Lock()
    config = load_config()

    def processor():
        """Handle processor."""
        return O38IntentProcessor(config)

    worker = IntentWorkerThread(
        processor,
        lambda output, metadata: _send(node, lock, output, metadata),
        queue_size=config.get("queue_size", 64),
    )
    worker.start()
    try:
        for event in node:
            if event["type"] == "STOP" or (
                event["type"] == "INPUT_CLOSED" and event.get("id") != "model_switch"
            ):
                break
            if event["type"] == "INPUT" and event["id"] == "keypoints":
                worker.submit(("keypoints", event["value"], event.get("metadata")))
            if event["type"] == "INPUT" and event["id"] == "model_switch":
                worker.submit(("model_switch", event["value"]))
    finally:
        worker.stop(drain=True)


def _send(node, lock, output, metadata):
    with lock:
        node.send_output("intent", output, metadata)


if __name__ == "__main__":
    main()
