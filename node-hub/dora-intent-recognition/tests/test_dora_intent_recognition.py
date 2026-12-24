import ast
import json
import subprocess
import sys
import threading
import time
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
from dora_intent_recognition import models as _builtin_models  # noqa: F401
from dora_intent_recognition.contract import (
    PersonPose,
    arrow_to_persons,
    build_metadata,
    extract_upstream_header,
    load_frame_dictionary,
    persons_to_arrow,
    validate_metadata,
)
from dora_intent_recognition.main import O38IntentProcessor, load_config, main
from dora_intent_recognition.models.placeholder import PlaceholderIntentModel
from dora_intent_recognition.models.rule_based import RuleBasedIntentModel
from dora_intent_recognition.registry import (
    BaseIntentModel,
    IntentModelRegistry,
    list_intent_models,
)
from dora_intent_recognition.schema import (
    IntentPrediction,
    arrow_to_intent,
    describe_io_schema,
    intent_to_arrow,
)
from dora_intent_recognition.worker import IntentWorkerThread


@pytest.mark.parametrize("max_age,age,expected", [(10, 5, "ok"), (10, 15, "stale"), (0, 15, "ok")])
def test_timestamp_staleness(monkeypatch, max_age, age, expected):
    monkeypatch.setenv("O38_MAX_AGE_MS", str(max_age))
    config = load_config()
    assert config["max_age_ms"] == max_age

    class Model(RuleBasedIntentModel):
        resets = 0

        def reset(self):
            self.resets += 1
            super().reset()

    model = Model()
    model.resets = 0
    processor = O38IntentProcessor(config, model=model, clock_ns=lambda: 20_000_000)
    metadata = build_metadata("mocap_world", 20_000_000 - age * 1_000_000, 1, "test")
    output, result = processor.process_keypoints_event(
        persons_to_arrow([make_mocap_person("idle")]),
        metadata,
    )
    assert result["validity"] == expected
    assert result["stamp_missing"] is False
    if expected == "stale":
        pred = arrow_to_intent(output)
        assert (pred.planner_action, pred.intent, pred.confidence) == ("pause", "none", 0.0)
        assert pred.evidence == "keypoints_timestamp_expired(age_ms=15.0 > max_age_ms=10.0)"
        assert model.resets == 1
    else:
        assert model.resets == 0


@pytest.mark.parametrize(
    "value,yaml_value", [(-1, "-1"), (float("nan"), ".nan"), (float("inf"), ".inf"), (True, "true")]
)
def test_invalid_max_age(tmp_path, monkeypatch, value, yaml_value):
    monkeypatch.delenv("O38_MAX_AGE_MS", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(f"max_age_ms: {yaml_value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_age_ms must be a finite non-negative number"):
        load_config(config_path)
    with pytest.raises(ValueError, match="max_age_ms must be a finite non-negative number"):
        O38IntentProcessor({"max_age_ms": value})


def test_no_forbidden_intent_runtime_imports():
    forbidden = {"ultralytics", "torch", "cv2", "dora_sow_common"}
    violations = []
    for path in (Path(__file__).resolve().parents[1] / "dora_intent_recognition").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.append(node.module)
            violations.extend(
                (path.name, node.lineno, name) for name in names if name.split(".")[0] in forbidden
            )
    assert not violations


def test_local_contract_timestamp_provenance_and_keypoint_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr("dora_intent_recognition.contract.time.time_ns", lambda: 999)
    for metadata in (None, [], "invalid", {}):
        header = extract_upstream_header(metadata, "mocap_world", 7)
        assert header == {
            "stamp_ns": 999,
            "stamp_missing": True,
            "frame_id": "mocap_world",
            "header_seq": 7,
            "validity": "ok",
            "reason": "",
        }
    for missing in (True, False):
        header = extract_upstream_header(
            {"stamp_ns": 100, "stamp_missing": missing},
            "mocap_world",
            7,
        )
        assert header["stamp_ns"] == 100 and header["stamp_missing"] is missing
    frames = tmp_path / "frames.yaml"
    frames.write_text("frames: [custom_frame]\n", encoding="utf-8")
    assert load_frame_dictionary(frames) == {"custom_frame"}
    assert "mocap_world" in load_frame_dictionary()
    original = make_mocap_person("handover_reach")
    (decoded,) = arrow_to_persons(persons_to_arrow([original]))
    for name in ("bbox_xyxy", "keypoints_xy", "keypoints_conf"):
        np.testing.assert_array_equal(getattr(decoded, name), getattr(original, name))
    assert decoded.person_index == original.person_index
    assert decoded.valid_keypoint_count == original.valid_keypoint_count
    assert decoded.person_conf == pytest.approx(original.person_conf)
    assert decoded.mean_keypoint_conf == pytest.approx(original.mean_keypoint_conf)
    assert arrow_to_persons(persons_to_arrow([])) == []


def test_intent_worker_off_main_thread_and_ordered_model_switch(caplog):
    processing_threads = []

    class Processor(O38IntentProcessor):
        def process_keypoints_event(self, value, metadata):
            processing_threads.append(threading.get_ident())
            return super().process_keypoints_event(value, metadata)

        def process_model_switch(self, value):
            processing_threads.append(threading.get_ident())
            return super().process_model_switch(value)

    def processor_factory():
        processing_threads.append(threading.get_ident())
        return Processor({**load_config(), "model_name": "rule_based"})

    outputs = []
    worker = IntentWorkerThread(
        processor_factory, lambda output, _: outputs.append(arrow_to_intent(output))
    )
    keypoints = persons_to_arrow([make_mocap_person("stop_signal")])
    metadata = build_metadata("mocap_world", 100, 1, "mocap", extra={"y_up": True})
    worker.start()
    worker.submit(("keypoints", keypoints, metadata))
    worker.submit(("model_switch", "placeholder"))
    worker.submit(("model_switch", "nonexistent"))
    worker.submit(("keypoints", keypoints, metadata))
    worker.stop(drain=True)

    assert len(processing_threads) == 5
    assert len(set(processing_threads)) == 1
    assert processing_threads[0] != threading.get_ident()
    assert [(item.model_name, item.intent) for item in outputs] == [
        ("rule_based", "stop_signal"),
        ("placeholder", "unknown"),
    ]
    assert any(
        record.levelname == "WARNING"
        and "Invalid model_switch request" in record.getMessage()
        and "nonexistent" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("failure_stage", ["processing", "publish"])
def test_intent_worker_recovers_from_item_failure(failure_stage, caplog):
    error = RuntimeError(f"{failure_stage} failed")
    processed, emitted = [], []

    def process(value, metadata):
        processed.append(value)
        if failure_stage == "processing" and value == 1:
            raise error
        return value, metadata

    def emit(value, metadata):
        if value == 1:
            raise error
        emitted.append(value)

    worker = IntentWorkerThread(lambda: SimpleNamespace(process_keypoints_event=process), emit)
    worker.start()
    try:
        for frame in (1, 2, 3):
            worker.submit(("keypoints", frame, {}))
    finally:
        worker.stop()
    assert processed == [1, 2, 3]
    assert emitted == [2, 3]
    assert worker.runtime_error is error
    assert worker.emit_error_count == int(failure_stage == "publish")
    assert worker.last_emit_error is (error if failure_stage == "publish" else None)
    assert str(error) in caplog.text


def test_intent_worker_submit_raises_after_fatal_exit():
    error = BaseException("fatal intent worker error")

    def process(value, metadata):
        raise error

    worker = IntentWorkerThread(
        lambda: SimpleNamespace(process_keypoints_event=process),
        lambda *_: pytest.fail("unexpected publish"),
    )
    worker.start()
    try:
        worker.submit(("keypoints", 1, {}))
        worker.thread.join(timeout=5)
        assert not worker.thread.is_alive()
        with pytest.raises(BaseException, match="fatal intent worker error") as caught:
            worker.submit(("keypoints", 2, {}))
        assert caught.value is error
    finally:
        worker.stop()
    worker.submit(("keypoints", 3, {}))


def test_load_config_o38_queue_size(monkeypatch):
    monkeypatch.setenv("O38_QUEUE_SIZE", "32")
    assert load_config()["queue_size"] == 32
    monkeypatch.setenv("O38_QUEUE_SIZE", "0")
    with pytest.raises(ValueError, match="queue_size"):
        load_config()


def test_main_raises_outside_dora(monkeypatch):
    if find_spec("dora") is None:
        monkeypatch.setitem(sys.modules, "dora", None)
    with pytest.raises(Exception):
        main()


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


def test_schema_arrow_roundtrip_and_declaration():
    pred = IntentPrediction(
        intent_class="handover_reach",
        confidence=0.88,
        planner_action="cooperate",
        model_name="rule_based",
        model_version="1.0.0",
        scores=(0.0, 0.88, 0.0, 0.0),
        window_start_ns=123,
        primary_person_index=0,
        evidence="L_arm_reach",
    )
    arr = intent_to_arrow(pred)
    restored = arrow_to_intent(arr)
    assert restored.intent == "handover_reach"
    assert restored.planner_action == "cooperate"
    assert restored.model_name == "rule_based"
    assert restored.confidence == pytest.approx(0.88, abs=1e-5)
    assert restored.scores == pytest.approx((0.0, 0.88, 0.0, 0.0))
    assert restored.window_start_ns == 123

    desc = describe_io_schema()
    assert desc["operator_id"] == "O-38"
    assert "keypoints" in desc["inputs"]
    assert "intent" in desc["outputs"]

    with pytest.raises(ValueError):
        intent_to_arrow(
            IntentPrediction("invalid_intent", 0.5, "pause", "m", "1"),
            allowed_classes=["idle"],
        )


def test_registry_lists_builtins_and_switches_models():
    registered = list_intent_models()
    assert "rule_based" in registered
    assert "placeholder" in registered

    custom_reg = IntentModelRegistry()

    class CustomLearnedStub(BaseIntentModel):
        model_name = "learned_stub"
        model_version = "2.0.0"

        def predict(self, persons, context=None):
            return IntentPrediction(
                "stop_signal",
                0.91,
                "pause",
                self.model_name,
                self.model_version,
                primary_person_index=0,
                evidence="stub",
            )

    custom_reg.register("learned_stub", CustomLearnedStub)
    m = custom_reg.create("learned_stub")
    out = m.predict([make_mocap_person("idle")])
    assert out.intent == "stop_signal" and out.model_name == "learned_stub"

    with pytest.raises(KeyError):
        custom_reg.create("nonexistent")


def test_rule_based_all_mocap_intents():
    cfg = load_config()
    proc = O38IntentProcessor(cfg)

    cases = [
        ("idle", 1.80, "idle", "continue"),
        ("approaching_workspace", 0.65, "approaching_workspace", "yield"),
        ("handover_reach", 1.55, "handover_reach", "cooperate"),
        ("stop_signal", 1.55, "stop_signal", "pause"),
    ]
    for pose_kind, x_m, exp_intent, exp_action in cases:
        person = make_mocap_person(pose_kind, center_x_m=x_m)
        meta_in = build_metadata(
            "mocap_world",
            time.time_ns(),
            1,
            "mocap_test",
            extra={"y_up": True, "robot_x_m": 0.0, "robot_y_m": 1.10},
        )
        out_arr, meta_out = proc.process_keypoints_event(persons_to_arrow([person]), meta_in)
        assert validate_metadata(meta_out)[0]
        assert meta_out["validity"] == "ok"
        assert meta_out["frame_id"] == "mocap_world"
        assert meta_out["stamp_ns"] == meta_in["stamp_ns"]
        pred = arrow_to_intent(out_arr)
        assert pred.intent == exp_intent
        assert pred.planner_action == exp_action
        assert pred.confidence >= 0.55


def test_rule_based_camera_y_down_geometry():
    cfg = load_config()
    proc = O38IntentProcessor(cfg)

    # Pixel coordinates (y points down): wrist clearly above shoulder & nose -> stop_signal
    pts = np.zeros((17, 2), dtype=np.float32)
    pts[0] = [320, 180]  # nose
    pts[5] = [360, 240]  # left_shoulder
    pts[6] = [280, 240]  # right_shoulder
    pts[9] = [365, 140]  # left_wrist raised above nose & shoulder (smaller y)
    pts[10] = [275, 340]  # right_wrist down
    pts[11] = [350, 380]
    pts[12] = [290, 380]
    confs = np.full(17, 0.92, dtype=np.float32)
    person = PersonPose(
        0, np.array([240, 120, 400, 460], dtype=np.float32), 0.92, pts, confs, 17, 0.92
    )
    meta_in = build_metadata(
        "camera_color_optical_frame",
        123456,
        7,
        "o39_human_keypoints",
        extra={"image_height": 720, "image_width": 1280},
    )
    out_arr, meta_out = proc.process_keypoints_event(persons_to_arrow([person]), meta_in)
    assert meta_out["validity"] == "ok"
    pred = arrow_to_intent(out_arr)
    assert pred.intent == "stop_signal"
    assert pred.planner_action == "pause"


def test_validity_low_confidence_missing_and_rejected():
    cfg = load_config()
    proc = O38IntentProcessor(cfg)

    # 1. Explicit low_confidence from low-score person keypoints
    low_person = make_mocap_person("low_confidence")
    meta_ok = build_metadata("mocap_world", 100, 1, "mocap", extra={"y_up": True})
    out_arr, meta_out = proc.process_keypoints_event(persons_to_arrow([low_person]), meta_ok)
    assert validate_metadata(meta_out)[0]
    assert meta_out["validity"] == "low_confidence"
    assert meta_out["reason"] != ""
    assert arrow_to_intent(out_arr).planner_action == "pause"

    # 2. Upstream missing propagates cleanly without dropping
    meta_missing = build_metadata(
        "camera_color_optical_frame", 200, 2, "o39_human_keypoints", "missing", "no_person_detected"
    )
    out_arr, meta_out = proc.process_keypoints_event(persons_to_arrow([]), meta_missing)
    assert validate_metadata(meta_out)[0]
    assert meta_out["validity"] == "missing"
    assert arrow_to_intent(out_arr).intent == "none"

    # 3. Malformed payload rejected cleanly without crashing
    out_arr, meta_out = proc.process_keypoints_event(pa.array([1, 2, 3]), meta_ok)
    assert validate_metadata(meta_out)[0]
    assert meta_out["validity"] == "rejected"
    assert meta_out["reason"].startswith("keypoints_decode_failed")
    assert arrow_to_intent(out_arr).planner_action == "pause"


def test_hot_swap_reference_to_placeholder():
    cfg = load_config()
    proc = O38IntentProcessor(cfg)
    person = make_mocap_person("stop_signal", center_x_m=1.55)
    meta_in = build_metadata("mocap_world", 500, 1, "mocap", extra={"y_up": True})

    out_ref, meta_ref = proc.process_keypoints_event(persons_to_arrow([person]), meta_in)
    pred_ref = arrow_to_intent(out_ref)
    assert pred_ref.model_name == "rule_based"
    assert pred_ref.intent == "stop_signal"
    assert meta_ref["validity"] == "ok"

    # Switch model via registry only 鈥?zero input/output schema changes
    proc.switch_model("placeholder")
    out_ph, meta_ph = proc.process_keypoints_event(persons_to_arrow([person]), meta_in)
    pred_ph = arrow_to_intent(out_ph)
    assert pred_ph.model_name == "placeholder"
    assert pred_ph.intent_class == "unknown"
    assert pred_ph.confidence == 0.0
    assert meta_ph["validity"] == "low_confidence"
    assert out_ph.type == out_ref.type
    assert validate_metadata(meta_ph)[0]


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        *[
            ({"confidence": value}, "confidence")
            for value in (float("nan"), float("inf"), 1.5, -0.2)
        ],
        ({"intent_class": "unsupported"}, "intent_label"),
        ({"planner_action": "unsupported"}, "recommended_action"),
        ({"primary_person_index": 2**40}, "invalid_model_prediction"),
    ],
)
def test_invalid_custom_predictions_rejected(changes, field):
    class InvalidPredictionModel(BaseIntentModel):
        def predict(self, persons, context=None):
            return replace(IntentPrediction("idle", 0.9, "continue", "custom", "1"), **changes)

    proc = O38IntentProcessor(load_config(), model=InvalidPredictionModel())
    payload = persons_to_arrow([make_mocap_person("idle")])
    header = build_metadata("mocap_world", 100, 1, "mocap", "low_confidence", "occluded")
    output, meta = proc.process_keypoints_event(payload, header)
    assert validate_metadata(meta)[0]
    assert meta["validity"] == "rejected" and field in meta["reason"]
    pred = arrow_to_intent(output)
    assert (pred.intent, pred.planner_action, pred.confidence) == ("unknown", "hold", 0.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("stamp_ns", True),
        ("stamp_ns", -1),
        ("stamp_ns", "100"),
        ("stamp_ns", None),
        ("header_seq", False),
        ("header_seq", -1),
        ("header_seq", "1"),
        ("frame_id", "unknown_frame"),
        ("frame_id", []),
        ("validity", []),
        ("validity", "stale"),
        ("reason", False),
        ("child_frame", 12),
        ("source", " "),
    ],
)
def test_invalid_upstream_header_is_sanitized(field, value):
    proc = O38IntentProcessor(load_config())
    header = build_metadata("mocap_world", 100, 1, "mocap")
    header[field] = value
    output, meta = proc.process_keypoints_event(None, header)
    assert validate_metadata(meta)[0]
    assert meta["validity"] == "rejected" and meta["reason"].startswith("invalid_upstream_header")
    assert arrow_to_intent(output).intent == "unknown"


@pytest.mark.parametrize(
    "validity", ["ok", "stale", "unpaired", "missing", "low_confidence", "rejected"]
)
def test_upstream_validity_scenario_and_stamp_provenance_are_preserved(validity):
    proc = O38IntentProcessor(
        {"low_conf_intent_threshold": 0.0, "max_age_ms": 1},
        model=PlaceholderIntentModel(),
        clock_ns=lambda: 1_000_000_000,
    )
    header = build_metadata(
        "mocap_world",
        100,
        1,
        "mocap",
        validity,
        "" if validity == "ok" else "upstream issue",
        extra={
            "scenario_step": "s1",
            "scenario_name": "test",
            "expected_behavior": validity,
            "stamp_missing": True,
        },
    )
    output, meta = proc.process_keypoints_event(
        persons_to_arrow([make_mocap_person("idle")]), header
    )
    expected_validity = "low_confidence" if validity == "ok" else validity
    assert validate_metadata(meta)[0] and meta["validity"] == expected_validity
    assert (meta["scenario_step"], meta["scenario_name"], meta["expected_behavior"]) == (
        "s1",
        "test",
        validity,
    )
    assert meta["stamp_ns"] == 100 and meta["stamp_missing"] is True
    if validity != "ok":
        assert arrow_to_intent(output).confidence == 0.0


def test_o39_to_o38_preserves_backfilled_timestamp():
    stamp = 100
    keypoints = persons_to_arrow([make_mocap_person("idle")])
    pose_metadata = build_metadata(
        "mocap_world",
        stamp,
        1,
        "o39_human_keypoints",
        extra={"stamp_missing": True},
    )
    processor = O38IntentProcessor(
        {"max_age_ms": 1},
        model=RuleBasedIntentModel(),
        clock_ns=lambda: stamp + 1_000_000_000,
    )
    _, metadata = processor.process_keypoints_event(keypoints, pose_metadata)
    assert validate_metadata(metadata) == (True, [])
    assert metadata["stamp_ns"] == stamp and metadata["stamp_missing"] is True
    assert metadata["validity"] == "ok"
    _, captured = processor.process_keypoints_event(
        keypoints,
        {**pose_metadata, "stamp_missing": False},
    )
    assert captured["stamp_ns"] == stamp and captured["stamp_missing"] is False
    assert captured["validity"] == "stale"


def test_optional_o39_backfilled_timestamp_integration(monkeypatch):
    pose_root = Path(__file__).resolve().parents[2] / "dora-yolo26-pose"
    if not pose_root.is_dir():
        pytest.skip("Sibling pose node is not part of the standalone package")
    pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(pose_root))
    from dora_yolo26_pose.main import O39PoseProcessor

    raw = np.zeros((1, 1, 57), dtype=np.float32)
    raw[0, 0, :6] = [4, 4, 6, 6, 0.9, 0]
    raw[0, 0, 6:] = np.tile([4, 4, 0.9], 17)
    backend = SimpleNamespace(
        backend_name="fake",
        device="cpu",
        infer=lambda inputs: SimpleNamespace(outputs=[raw], infer_ms=1.0),
        close=lambda: None,
    )
    with O39PoseProcessor({"imgsz": 8}, backend) as pose:
        keypoints, pose_metadata = pose.process_image_event(
            bytes(192),
            {"encoding": "bgr8", "height": 8, "width": 8, "header_seq": 1},
        )
    assert pose_metadata["validity"] == "ok" and pose_metadata["stamp_missing"] is True
    stamp = pose_metadata["stamp_ns"]
    processor = O38IntentProcessor(
        {"max_age_ms": 1},
        model=RuleBasedIntentModel(),
        clock_ns=lambda: stamp + 1_000_000_000,
    )
    _, metadata = processor.process_keypoints_event(keypoints, pose_metadata)
    assert validate_metadata(metadata) == (True, [])
    assert metadata["stamp_ns"] == stamp and metadata["stamp_missing"] is True
    assert metadata["validity"] == "ok"
    _, captured = processor.process_keypoints_event(
        keypoints,
        {**pose_metadata, "stamp_missing": False},
    )
    assert captured["stamp_ns"] == stamp and captured["stamp_missing"] is False
    assert captured["validity"] == "stale"


def test_missing_required_upstream_fields_are_rejected():
    output, meta = O38IntentProcessor(load_config()).process_keypoints_event(None, {})
    assert validate_metadata(meta)[0] and meta["validity"] == "rejected"
    assert "source: required" in meta["reason"]
    assert arrow_to_intent(output).intent == "unknown"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("idle", "handover_reach"),
        ("idle", "stop_signal"),
        ("handover_reach", "approaching_workspace"),
        ("handover_reach", "stop_signal"),
        ("approaching_workspace", "stop_signal"),
    ],
)
def test_multi_person_intent_priority(first, second):
    persons = [
        make_mocap_person(kind, person_index=index) for index, kind in enumerate((first, second))
    ]
    model = RuleBasedIntentModel()
    for order in (persons, persons[::-1]):
        pred = model.predict(order, {"frame_id": "mocap_world", "robot_xy": (0.0, 1.1)})
        assert pred.intent == second and pred.primary_person_index == 1


@pytest.mark.parametrize("bbox", [[0, 0, 0, 720], [10, 0, 0, 720], [0, 720, 10, 0], [0, 0, 10, 0]])
def test_degenerate_bbox_cannot_trigger_proximity(bbox):
    person = make_mocap_person("idle")
    person = replace(person, bbox_xyxy=np.array(bbox), keypoints_xy=-person.keypoints_xy)
    pred = RuleBasedIntentModel().predict([person], {"image_width": 1280, "image_height": 720})
    assert pred.intent == "idle"


@pytest.mark.parametrize(
    ("stamp", "intent"),
    [
        (-1, "idle"),
        (0, "idle"),
        (99, "idle"),
        (100, "idle"),
        (101, "approaching_workspace"),
        (10**100, "idle"),
    ],
)
def test_temporal_approach_requires_valid_timestamp_interval(stamp, intent):
    model = RuleBasedIntentModel()
    person = make_mocap_person("idle")
    person = replace(
        person, keypoints_xy=-person.keypoints_xy * 100, bbox_xyxy=person.bbox_xyxy * 100
    )
    context = {"image_height": 720, "stamp_ns": 100}
    assert model.predict([person], context).intent == "idle"
    larger = replace(person, keypoints_xy=person.keypoints_xy * 2, bbox_xyxy=person.bbox_xyxy * 2)
    pred = model.predict([larger], {**context, "stamp_ns": stamp})
    assert pred.intent == intent and np.isfinite(pred.confidence)


@pytest.mark.parametrize(("dimension", "value"), [("image_width", 0), ("image_height", -1)])
def test_nonpositive_image_dimensions_cannot_trigger_proximity(dimension, value):
    with pytest.raises(ValueError, match=dimension):
        RuleBasedIntentModel({dimension: value})
    person = make_mocap_person("idle")
    person = replace(
        person, bbox_xyxy=np.array([0, 0, 100, 720]), keypoints_xy=-person.keypoints_xy
    )
    context = {"image_width": 1280, "image_height": 720}
    assert RuleBasedIntentModel().predict([person], context).intent == "approaching_workspace"
    assert RuleBasedIntentModel().predict([person], {**context, dimension: value}).intent == "idle"


@pytest.mark.parametrize(
    ("gesture", "joint"),
    [
        ("stop_signal", 10),
        ("stop_signal", 6),
        ("handover_reach", 9),
        ("handover_reach", 5),
    ],
)
def test_low_confidence_gesture_joint_disables_gesture(gesture, joint):
    person = make_mocap_person(gesture)
    person.keypoints_conf[joint] = 0.1
    model = RuleBasedIntentModel()
    assert model.predict([person], {"frame_id": "mocap_world"}).intent == "idle"


def test_mocap_distance_is_relative_to_both_robot_coordinates():
    model = RuleBasedIntentModel()
    person = make_mocap_person("idle", center_x_m=5.0, base_y_m=2.0)
    context = {"frame_id": "mocap_world"}
    assert model.predict([person], {**context, "robot_xy": (5.0, 0.0)}).intent == "idle"
    assert (
        model.predict([person], {**context, "robot_xy": (5.0, 3.0)}).intent
        == "approaching_workspace"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("default_intent", "unknown_intent"),
        ("default_action", "unknown_action"),
        ("default_confidence", float("nan")),
        ("default_confidence", float("inf")),
    ],
)
def test_placeholder_rejects_invalid_parameters(field, value):
    with pytest.raises(ValueError, match=field):
        PlaceholderIntentModel({field: value})


@pytest.mark.parametrize("value", [1.5, -0.2])
def test_placeholder_rejects_out_of_range_confidence(value):
    with pytest.raises(ValueError, match="default_confidence"):
        PlaceholderIntentModel({"default_confidence": value})


def test_model_switch_payload_and_startup_override(monkeypatch):
    monkeypatch.setenv("O38_MODEL_NAME", " PLACEHOLDER ")
    proc = O38IntentProcessor(load_config())
    assert proc.model.model_name == "placeholder"
    assert proc.model.default_confidence == 0.0
    proc.switch_model(" RULE_BASED ")
    assert proc.model.model_name == "rule_based"
    proc.process_model_switch(
        pa.array(['{"model_name":" Placeholder ","kwargs":{"default_intent":"stop_signal"}}'])
    )
    assert proc.model.model_name == "placeholder" and proc.model.default_intent == "stop_signal"
    existing_model = proc.model
    for payload in (
        pa.array([]),
        "{invalid",
        {},
        '{"model_name":"placeholder","params":[]}',
        "unknown",
    ):
        with pytest.raises((ValueError, TypeError, KeyError)):
            proc.process_model_switch(payload)
        assert proc.model is existing_model
    proc.process_model_switch(
        pa.array([{"model_name": "rule_based", "params": {"min_valid_keypoints": 8}}])
    )
    assert proc.model.min_valid_keypoints == 8
    proc.process_model_switch("placeholder")
    assert proc.model.default_intent == "unknown"


def test_node_continues_processing_after_model_switch_input_closes(monkeypatch, caplog):
    monkeypatch.setenv("O38_MODEL_NAME", "rule_based")
    keypoints = persons_to_arrow([make_mocap_person("stop_signal")])
    header = build_metadata("mocap_world", 100, 1, "mocap")
    switch = pa.array(
        list(b'{"name":"placeholder","params":{"default_intent":"handover_reach"}}'),
        type=pa.uint8(),
    )
    events = [
        {"type": "INPUT", "id": "keypoints", "value": keypoints, "metadata": header},
        {"type": "INPUT", "id": "model_switch", "value": switch},
        {"type": "INPUT", "id": "model_switch", "value": pa.array(["nonexistent"])},
        {"type": "INPUT_CLOSED", "id": "model_switch"},
        {"type": "INPUT", "id": "keypoints", "value": keypoints, "metadata": header},
        {"type": "INPUT_CLOSED", "id": "keypoints"},
    ]
    outputs = []

    class EventNode:
        def __iter__(self):
            return iter(events)

        def send_output(self, port, value, metadata):
            assert port == "intent" and validate_metadata(metadata)[0]
            outputs.append(arrow_to_intent(value))

    monkeypatch.setitem(sys.modules, "dora", SimpleNamespace(Node=EventNode))
    main()
    assert [(item.model_name, item.intent) for item in outputs] == [
        ("rule_based", "stop_signal"),
        ("placeholder", "handover_reach"),
    ]
    assert "Invalid model_switch request" in caplog.text


def test_intent_main_recovers_after_publish_failure(monkeypatch, caplog):
    monkeypatch.setenv("O38_MODEL_NAME", "placeholder")
    monkeypatch.setenv("O38_MAX_AGE_MS", "0")
    keypoints = persons_to_arrow([make_mocap_person("idle")])
    attempted, emitted = [], []

    class EventNode:
        def __iter__(self):
            for frame in (1, 2, 3):
                yield {
                    "type": "INPUT",
                    "id": "keypoints",
                    "value": keypoints,
                    "metadata": build_metadata("mocap_world", 100, frame, "test"),
                }
            yield {"type": "STOP"}

        def send_output(self, port, value, metadata):
            assert port == "intent" and metadata["validity"] == "low_confidence"
            attempted.append(metadata["header_seq"])
            if len(attempted) == 1:
                raise RuntimeError("publish failed")
            emitted.append(metadata["header_seq"])

    monkeypatch.setitem(sys.modules, "dora", SimpleNamespace(Node=EventNode))
    main()
    assert attempted == [1, 2, 3]
    assert emitted == [2, 3]
    assert "RuntimeError: publish failed" in caplog.text


def test_benchmark_generates_distinct_scenario_intents(tmp_path, monkeypatch):
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    import benchmark as bench_module

    out_json = tmp_path / "bench_o38.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "--model-name",
            "rule_based",
            "--num-frames",
            "8",
            "--warmup",
            "0",
            "--output-json",
            str(out_json),
        ],
    )
    assert bench_module.main() == 0
    record = json.loads(out_json.read_text(encoding="utf-8"))
    by_step = {
        sample["scenario_step"]: (
            sample["metadata"]["validity"],
            sample["prediction"]["intent"],
            sample["prediction"]["planner_action"],
        )
        for sample in record["sample_outputs"]
    }
    assert by_step["step1_standby_idle"] == ("ok", "idle", "continue")
    assert by_step["step2_operator_approaches"] == ("ok", "approaching_workspace", "yield")
    assert by_step["step3_handover_reach"] == ("ok", "handover_reach", "cooperate")
    assert by_step["step4_raise_hand_pause"] == ("ok", "stop_signal", "pause")
    assert by_step["step5_resume_handover"] == ("ok", "handover_reach", "cooperate")
    assert by_step["step6_return_idle"] == ("ok", "idle", "continue")
    assert by_step["step7_occluded_low_conf"][0] == "low_confidence"
    assert by_step["step7_occluded_low_conf"][2] == "pause"
    assert by_step["step8_operator_left"] == ("missing", "none", "continue")
    assert record["intent_counts"] == {
        "idle": 3,
        "approaching_workspace": 1,
        "handover_reach": 2,
        "stop_signal": 1,
        "none": 1,
    }


@pytest.mark.parametrize(
    "prediction",
    [
        IntentPrediction("idle", 0.5, "continue", "m", "1", scores=(0.1,)),
        IntentPrediction("idle", 0.5, "continue", "m", "1", scores=(float("nan"), 0.0)),
        IntentPrediction("idle", 0.5, "continue", "m", "1", scores=(0.5, 0.0), window_start_ns=-1),
    ],
)
def test_intent_arrow_rejects_invalid_score_vectors_and_window(prediction):
    with pytest.raises(ValueError):
        intent_to_arrow(prediction, ["idle", "stop_gesture"])


def test_intent_classes_environment_and_placeholder_zero_threshold(monkeypatch):
    monkeypatch.setenv(
        "O38_CLASSES",
        '["idle","reach_shared_zone","offer_object","withdraw","stop_gesture"]',
    )
    monkeypatch.setenv("O38_CONFIDENCE_THRESHOLD", "0.0")
    config = load_config()
    processor = O38IntentProcessor(config)
    processor.switch_model("placeholder")
    output, metadata = processor.process_keypoints_event(
        persons_to_arrow([make_mocap_person("idle")]),
        build_metadata("mocap_world", 500, 1, "test"),
    )
    prediction = arrow_to_intent(output)
    assert len(prediction.scores) == 5
    assert prediction.intent_class == "unknown" and prediction.confidence == 0.0
    assert prediction.scores == (0.0,) * 5
    assert metadata["validity"] == "low_confidence"
    assert metadata["reason"]


def test_window_start_tracks_and_resets_on_model_switch():
    processor = O38IntentProcessor({"model_name": "rule_based", "window_s": 1.0})
    payload = persons_to_arrow([make_mocap_person("idle")])
    starts = []
    for seq, stamp in enumerate((100, 500_000_100, 1_500_000_100), 1):
        output, _ = processor.process_keypoints_event(
            payload, build_metadata("mocap_world", stamp, seq, "test")
        )
        starts.append(arrow_to_intent(output).window_start_ns)
    assert starts == [100, 100, 500_000_100]
    processor.process_keypoints_event(
        persons_to_arrow([]),
        build_metadata("mocap_world", 1_600_000_000, 4, "test", "missing", "empty"),
    )
    output, _ = processor.process_keypoints_event(
        payload, build_metadata("mocap_world", 1_700_000_000, 5, "test")
    )
    assert arrow_to_intent(output).window_start_ns == 1_700_000_000
    processor.switch_model("rule_based")
    output, _ = processor.process_keypoints_event(
        payload, build_metadata("mocap_world", 2_000_000_000, 6, "test")
    )
    assert arrow_to_intent(output).window_start_ns == 2_000_000_000


def test_custom_classes_map_workspace_and_alias_actions():
    classes = ["idle", "reach_shared_zone", "offer_object", "withdraw", "stop_gesture"]
    processor = O38IntentProcessor(
        {"classes": classes, "workspace": {"x_min": -1.1, "x_max": 1.1, "y_min": 0.0, "y_max": 2.2}}
    )
    inside = make_mocap_person("idle", center_x_m=0.5)
    output, _ = processor.process_keypoints_event(
        persons_to_arrow([inside]), build_metadata("mocap_world", 1_000_000, 1, "test")
    )
    prediction = arrow_to_intent(output)
    assert prediction.intent_class == "reach_shared_zone"
    assert prediction.planner_action == "yield"
    assert len(prediction.scores) == len(classes)

    outside = make_mocap_person("idle", center_x_m=5.0)
    output, _ = processor.process_keypoints_event(
        persons_to_arrow([outside]), build_metadata("mocap_world", 2_000_000, 2, "test")
    )
    assert arrow_to_intent(output).intent_class == "idle"


def test_canonical_environment_values_override_legacy(monkeypatch):
    monkeypatch.setenv("O38_LOW_CONF_THRESHOLD", "0.2")
    monkeypatch.setenv("O38_CONFIDENCE_THRESHOLD", "0.7")
    monkeypatch.setenv("O38_FRAME_ID", "mocap_world")
    monkeypatch.setenv("O38_KEYPOINT_FRAME", "base_link")
    monkeypatch.setenv("O38_WINDOW_S", "2.5")
    monkeypatch.setenv("O38_CLASSES", "idle,stop_gesture")
    config = load_config()
    processor = O38IntentProcessor(config)
    assert processor.confidence_threshold == 0.7
    assert processor.keypoint_frame == "base_link"
    assert processor.window_s == 2.5
    assert processor.classes == ["idle", "stop_gesture"]


def test_shrinking_stop_gesture_preserves_stop_priority_and_ordinary_withdrawal():
    classes = ["idle", "reach_shared_zone", "offer_object", "withdraw", "stop_gesture"]
    for kind, label, action, evidence in (
        ("stop_signal", "stop_gesture", "pause", "R_wrist_raised"),
        ("idle", "withdraw", "continue", "scale_withdraw"),
    ):
        processor = O38IntentProcessor({"classes": classes})
        for seq, (gesture, scale) in enumerate((("idle", 240), (kind, 160)), start=1):
            person = make_mocap_person(gesture, center_x_m=0, person_conf=0.85)
            xy = person.keypoints_xy * (scale, -scale) + (640, 600)
            camera_person = replace(
                person,
                keypoints_xy=xy,
                bbox_xyxy=np.concatenate((xy.min(axis=0), xy.max(axis=0))),
            )
            header = build_metadata(
                "camera_color_optical_frame",
                seq * 100_000_000,
                seq,
                "test",
                extra={"image_height": 720, "image_width": 1280},
            )
            output, metadata = processor.process_keypoints_event(
                persons_to_arrow([camera_person]), header
            )
            pred = arrow_to_intent(output)
            assert metadata["validity"] == "ok"
            if seq == 1:
                assert pred.intent_class == "idle"
        assert pred.intent_class == label
        assert pred.planner_action == action
        assert evidence in pred.evidence
        assert pred.scores[classes.index(label)] == pytest.approx(pred.confidence, abs=1e-4)
        if label == "withdraw":
            assert pred.confidence == pytest.approx(0.8815, abs=1e-4)


def test_unmapped_idle_and_stop_return_degraded_unknown():
    idle = make_mocap_person("idle")
    stop = make_mocap_person("stop_signal", person_index=1)
    for classes, people, role in (
        (["offer_object", "stop_gesture"], [idle], "idle"),
        (["idle", "offer_object"], [stop], "stop"),
        (["idle", "offer_object"], [idle, stop], "stop"),
    ):
        processor = O38IntentProcessor({"classes": classes})
        output, meta = processor.process_keypoints_event(
            persons_to_arrow(people), build_metadata("mocap_world", 100, 1, "test")
        )
        pred = arrow_to_intent(output)
        assert pred.intent_class == "unknown"
        assert pred.confidence == 0.0
        assert pred.scores == (0.0, 0.0)
        assert pred.planner_action == "pause"
        assert pred.primary_person_index == people[-1].person_index
        assert meta["validity"] == "low_confidence"
        assert meta["reason"] == pred.evidence
        assert meta["reason"].startswith(f"unmapped_intent_role(role={role},")


def test_model_switch_rejects_conflicting_class_order_and_keeps_score_alignment():
    processor = O38IntentProcessor({})
    people = persons_to_arrow([make_mocap_person("stop_signal")])
    processor.process_keypoints_event(people, build_metadata("mocap_world", 100, 1, "test"))
    original = processor.model
    window = tuple(processor._window_stamps_ns)
    assert window == (100,)
    params = {"classes": list(reversed(processor.classes))}
    with pytest.raises(ValueError, match="must match processor classes and order"):
        processor.switch_model("rule_based", params=params)
    assert processor.model is original
    assert tuple(processor._window_stamps_ns) == window
    with pytest.raises(ValueError, match="must match processor classes and order"):
        processor.process_model_switch({"model_name": "rule_based", "params": params})
    assert processor.model is original
    assert tuple(processor._window_stamps_ns) == window

    processor.switch_model("placeholder")
    assert not processor._window_stamps_ns
    processor.switch_model("rule_based", params={"classes": list(processor.classes)})
    output, metadata = processor.process_keypoints_event(
        people, build_metadata("mocap_world", 200, 2, "test")
    )
    pred = arrow_to_intent(output)
    assert pred.intent_class == "stop_signal"
    assert pred.planner_action == "pause"
    classes = metadata["classes"].split(",")
    assert classes == processor.classes
    index = classes.index(pred.intent_class)
    assert pred.scores[index] == pytest.approx(pred.confidence, abs=1e-4)
    assert all(score == 0.0 for i, score in enumerate(pred.scores) if i != index)


def test_evaluate_hri_script_meets_acceptance_targets(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_hri.py"
    report_path = tmp_path / "hri.json"
    log_path = tmp_path / "hri.log"
    result = subprocess.run(
        [sys.executable, script, "--output-json", report_path, "--output-log", log_path],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["sample_count"] >= 120
    assert report["overall_accuracy"] >= 0.90
    for label in ("stop_signal", "stop_gesture"):
        assert report["stop_metrics"][label]["recall"] >= 0.95
    assert report["max_latency_ms"] < 2000.0
    assert report["degradation"]["passed"] and report["hot_switch"]["passed"]
    assert "passed=True" in log_path.read_text(encoding="utf-8")
