"""Evaluate O-38 on deterministic, labelled synthetic COCO-17 sequences."""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dora_intent_recognition.contract import PersonPose, build_metadata, persons_to_arrow
from dora_intent_recognition.main import O38IntentProcessor
from dora_intent_recognition.schema import DEFAULT_INTENT_CLASSES, arrow_to_intent

MOCAP = "mocap_world"
CAMERA = "camera_color_optical_frame"
ISSUE_CLASSES = ("idle", "reach_shared_zone", "offer_object", "withdraw", "stop_gesture")
WORKSPACE = {"x_min": -1.1, "x_max": 1.1, "y_min": 0.0, "y_max": 2.2}
SEED = 38


def pose(rng, kind, frame=MOCAP, scale=1.0, index=0):
    # Coordinates in meters relative to the feet, then projected for camera cases.
    xy = np.array(
        [
            (0, 1.63),
            (-0.03, 1.67),
            (0.03, 1.67),
            (-0.07, 1.64),
            (0.07, 1.64),
            (-0.21, 1.40),
            (0.21, 1.40),
            (-0.24, 1.14),
            (0.24, 1.14),
            (-0.23, 0.90),
            (0.23, 0.90),
            (-0.15, 0.94),
            (0.15, 0.94),
            (-0.16, 0.5),
            (0.16, 0.5),
            (-0.16, 0.05),
            (0.16, 0.05),
        ]
    )
    if kind in ("left", "both"):
        xy[7], xy[9] = (-0.28, 1.55), (-0.26, rng.uniform(1.63, 1.93))
    if kind in ("right", "both"):
        xy[8], xy[10] = (0.28, 1.55), (0.26, rng.uniform(1.63, 1.93))
    if kind in ("extend", "into_box"):
        xy[7], xy[9] = (-0.49, 1.36), (-rng.uniform(0.71, 0.86), rng.uniform(1.24, 1.41))
    xy *= rng.uniform(0.94, 1.06, 2)
    xy += rng.normal(0, 0.006, xy.shape)
    if frame == CAMERA:
        xy *= (240 * scale, -240 * scale)
        xy += (rng.uniform(390, 510) + index * 400, 640)
    else:
        center = {"near": 0.55, "into_box": 1.6}.get(kind, 2.4 + index)
        xy[:, 0] += center + rng.uniform(-0.09, 0.09)
    conf = rng.uniform(0.84, 0.99, 17)
    person_conf = rng.uniform(0.83, 0.97)
    if kind == "occluded":
        conf[:] = 0.1
        conf[[0, 5, 6]] = 0.42
        person_conf = 0.4
    return PersonPose(
        index,
        np.concatenate((xy.min(axis=0), xy.max(axis=0))),
        person_conf,
        xy,
        conf,
        int(np.count_nonzero(conf >= 0.30)),
        float(conf.mean()),
    )


def labelled_cases():
    # Each row labels the final frame. A non-unit scale requires an idle reference frame.
    for frame in (MOCAP, CAMERA):
        yield "A", frame, ("stand",), 1.0, "idle"
        yield "A", frame, ("extend",), 1.0, "handover_reach"
        for raised in ("left", "right", "both"):
            yield "A", frame, (raised,), 1.0, "stop_signal"
        yield "A", frame, ("stand", "right"), 1.0, "stop_signal"
        yield "A", frame, ("left", "extend"), 1.0, "stop_signal"
    yield "A", MOCAP, ("near",), 1.0, "approaching_workspace"
    yield "A", CAMERA, ("stand",), 1.34, "approaching_workspace"
    yield "A", CAMERA, ("right",), 2 / 3, "stop_signal"
    yield "B", MOCAP, ("stand",), 1.0, "idle"
    yield "B", MOCAP, ("into_box",), 1.0, "reach_shared_zone"
    yield "B", MOCAP, ("extend",), 1.0, "offer_object"
    yield "B", CAMERA, ("extend",), 2 / 3, "offer_object"
    yield "B", CAMERA, ("stand",), 2 / 3, "withdraw"
    yield "B", CAMERA, ("right",), 2 / 3, "stop_gesture"


def metrics(samples, classes):
    counts = Counter((s["expected"], s["predicted"]) for s in samples)
    labels = list(dict.fromkeys([*classes, *(s["predicted"] for s in samples)]))
    matrix = {c: {p: counts[c, p] for p in labels} for c in classes}
    per_class = {}
    for label, row in matrix.items():
        tp = row[label]
        support = sum(row.values())
        predicted = sum(r[label] for r in matrix.values())
        per_class[label] = {
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (predicted + support) if predicted + support else 0.0,
            "support": support,
        }
    return {
        "sample_count": len(samples),
        "overall_accuracy": sum(matrix[c][c] for c in classes) / len(samples),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def evaluate():
    rng = np.random.default_rng(SEED)
    latencies = []

    def process(processor, persons, frame=MOCAP, *, stamp_missing=False):
        seq = processor.seq + 1
        header = build_metadata(
            frame,
            seq * 100_000_000,
            seq,
            "evaluate_hri",
            extra={"image_width": 1280, "image_height": 720, "stamp_missing": stamp_missing},
        )
        inputs = persons_to_arrow(persons)
        start = time.perf_counter_ns()
        output, metadata = processor.process_keypoints_event(inputs, header)
        latencies.append((time.perf_counter_ns() - start) / 1e6)
        return arrow_to_intent(output), metadata

    schemas = {"A": DEFAULT_INTENT_CLASSES, "B": ISSUE_CLASSES}
    samples = []
    for suite, frame, kinds, scale, expected in labelled_cases():
        for _ in range(10):
            proc = O38IntentProcessor({"classes": schemas[suite], "workspace": WORKSPACE})
            if scale != 1.0:
                process(proc, [pose(rng, "stand", frame)], frame)
            persons = [pose(rng, kind, frame, scale, i) for i, kind in enumerate(kinds)]
            pred, meta = process(proc, persons, frame)
            samples.append(
                {
                    "suite": suite,
                    "frame": frame,
                    "poses": kinds,
                    "scale": scale,
                    "expected": expected,
                    "predicted": pred.intent_class,
                    "action": pred.planner_action,
                    "validity": meta["validity"],
                    "evidence": pred.evidence,
                    "confidence": pred.confidence,
                    "latency_ms": latencies[-1],
                }
            )

    # Suite C checks output policy separately from classification accuracy.
    idle = pose(rng, "stand")
    stop = pose(rng, "right", index=1)
    proc = O38IntentProcessor({})
    checks = {}
    pred, meta = process(proc, [pose(rng, "occluded")])
    checks["occlusion"] = meta["validity"] == "low_confidence" and pred.planner_action == "pause"
    pred, meta = process(proc, [])
    checks["empty"] = meta["validity"] == "missing" and pred.planner_action == "continue"
    timed = O38IntentProcessor({"max_age_ms": 10}, clock_ns=lambda: 1_000_000_000)
    pred, meta = process(timed, [idle])
    checks["expired"] = meta["validity"] == "stale" and pred.planner_action == "pause"
    pred, meta = process(timed, [idle], stamp_missing=True)
    checks["stamp_missing"] = meta["stamp_missing"] is True and meta["validity"] == "ok"
    for role, classes, people in (
        ("idle", ["offer_object", "stop_gesture"], [idle]),
        ("stop", ["idle", "offer_object"], [idle, stop]),
    ):
        pred, meta = process(O38IntentProcessor({"classes": classes}), people)
        checks[f"unmapped_{role}"] = (
            meta["validity"] == "low_confidence"
            and meta["reason"].startswith(f"unmapped_intent_role(role={role},")
            and pred.intent_class == "unknown"
            and pred.planner_action == "pause"
            and pred.confidence == 0
            and not any(pred.scores)
        )

    switch = {}
    proc = O38IntentProcessor({"workspace": WORKSPACE})
    pred, meta = process(proc, [stop])
    switch["initial_stop"] = pred.intent_class == "stop_signal" and pred.planner_action == "pause"
    original = proc.model
    window = tuple(proc._window_stamps_ns)
    try:
        proc.switch_model("rule_based", {"classes": proc.classes[::-1]})
    except ValueError:
        switch["rejected_order"] = (
            proc.model is original and tuple(proc._window_stamps_ns) == window
        )
    else:
        switch["rejected_order"] = False
    cases = (
        (idle, "idle", "continue"),
        (pose(rng, "extend"), "handover_reach", "cooperate"),
        (pose(rng, "near"), "approaching_workspace", "yield"),
        (stop, "stop_signal", "pause"),
    )
    proc.process_model_switch("placeholder")
    for person, label, _ in cases:
        pred, meta = process(proc, [person])
        switch[f"placeholder_{label}"] = (
            pred.intent_class == "unknown"
            and pred.planner_action == "pause"
            and meta["validity"] == "low_confidence"
            and pred.confidence == 0
            and not any(pred.scores)
        )
    proc.switch_model("rule_based", {"classes": list(proc.classes)})
    for person, label, action in cases:
        pred, meta = process(proc, [person])
        classes = meta["classes"].split(",")
        switch[f"restored_{label}"] = (
            meta["validity"] == "ok"
            and pred.intent_class == label
            and pred.planner_action == meta["planner_action"] == action
            and classes == proc.classes
            and pred.scores[classes.index(label)] == pred.confidence
        )

    report = metrics(samples, list(dict.fromkeys((*DEFAULT_INTENT_CLASSES, *ISSUE_CLASSES))))
    suites = {
        key: metrics([s for s in samples if s["suite"] == key], classes)
        for key, classes in schemas.items()
    }
    stops = {
        "stop_signal": suites["A"]["per_class"]["stop_signal"],
        "stop_gesture": suites["B"]["per_class"]["stop_gesture"],
    }
    latency = {
        "p50": float(np.percentile(latencies, 50)),
        "p95": float(np.percentile(latencies, 95)),
        "mean": float(np.mean(latencies)),
        "max": max(latencies),
    }
    return {
        **report,
        "seed": SEED,
        "suites": suites,
        "stop_metrics": stops,
        "latency_ms": latency,
        "max_latency_ms": latency["max"],
        "degradation": {"passed": all(checks.values()), "checks": checks},
        "hot_switch": {"passed": all(switch.values()), "checks": switch},
        "samples": samples,
        "passed": (
            len(samples) >= 120
            and report["overall_accuracy"] >= 0.90
            and all(m["recall"] >= 0.95 for m in stops.values())
            and latency["max"] <= 2000.0
            and all(checks.values())
            and all(switch.values())
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-log", type=Path)
    args = parser.parse_args()
    report = evaluate()
    lines = [
        f"O-38 synthetic HRI | seed={SEED} | samples={report['sample_count']}",
        f"overall_accuracy={report['overall_accuracy']:.4f}",
    ]
    for suite, result in report["suites"].items():
        lines.append(f"Suite {suite} | accuracy={result['overall_accuracy']:.4f}")
        for label, m in result["per_class"].items():
            lines.append(
                f"  {label}: precision={m['precision']:.4f} recall={m['recall']:.4f} "
                f"f1={m['f1']:.4f} support={m['support']}"
            )
    lines.append("Confusion matrix (true -> predicted counts)")
    lines.extend(f"  {label}: {row}" for label, row in report["confusion_matrix"].items())
    lines.append(
        "Latency (ms): " + " ".join(f"{k}={v:.4f}" for k, v in report["latency_ms"].items())
    )
    for group in ("degradation", "hot_switch"):
        lines.append(f"Suite C | {group} passed={report[group]['passed']}")
        lines.extend(f"  {key}: {value}" for key, value in report[group]["checks"].items())
    lines.append(f"passed={report['passed']}")
    log = "\n".join(lines) + "\n"
    print(log, end="")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_log:
        args.output_log.parent.mkdir(parents=True, exist_ok=True)
        args.output_log.write_text(log, encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
