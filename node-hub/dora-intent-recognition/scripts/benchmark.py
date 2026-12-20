import argparse
import json
import math
import os
import platform
import sys
import time
from collections import Counter
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from dora_intent_recognition.contract import PersonPose, build_metadata, persons_to_arrow
from dora_intent_recognition.main import O38IntentProcessor, load_config
from dora_intent_recognition.schema import arrow_to_intent


def _get_process_rss_mb() -> float | None:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("page_fault_count", wintypes.DWORD),
                *[
                    (name, ctypes.c_size_t)
                    for name in (
                        "peak_working_set_size",
                        "working_set_size",
                        "quota_peak_paged_pool_usage",
                        "quota_paged_pool_usage",
                        "quota_peak_non_paged_pool_usage",
                        "quota_non_paged_pool_usage",
                        "pagefile_usage",
                        "peak_pagefile_usage",
                    )
                ],
            ]

        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        counters = ProcessMemoryCounters(cb=ctypes.sizeof(ProcessMemoryCounters))
        if get_memory(get_process(), ctypes.byref(counters), counters.cb):
            return round(counters.working_set_size / 1024.0**2, 3) or None
        return None
    if sys.platform.startswith("linux"):
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return round(float(line.split()[1]) / 1024.0, 3) or None
        return None
    import resource

    divisor = 1024.0**2 if sys.platform == "darwin" else 1024.0
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 3) or None


def _add_measurement_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--consecutive-runs", type=int)
    parser.add_argument("--duration-sec", type=float)
    parser.add_argument("--target-fps", type=float)


def _validate_measurement_options(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    if args.num_frames <= 0 or args.warmup < 0:
        parser.error("--num-frames must be positive and --warmup must be non-negative")
    if args.consecutive_runs is not None and args.consecutive_runs <= 0:
        parser.error("--consecutive-runs must be positive")
    for name in ("duration_sec", "target_fps"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.duration_sec is not None and args.consecutive_runs is not None:
        parser.error("--duration-sec and --consecutive-runs are mutually exclusive")


def _measure(
    cycle: Callable[[int], None],
    count: int,
    *,
    warmup: int = 0,
    duration_sec: float | None = None,
    target_fps: float | None = None,
) -> dict:
    exceptions = 0
    first_error = None
    for seq in range(warmup):
        try:
            cycle(seq)
        except Exception as error:
            exceptions += 1
            first_error = first_error or f"{type(error).__name__}: {error}"

    start_rss = peak_rss = _get_process_rss_mb()
    start = time.perf_counter()
    frames = successful = 0
    elapsed = 0.0
    while (elapsed < duration_sec) if duration_sec is not None else (frames < count):
        try:
            cycle(warmup + frames)
            successful += 1
        except Exception as error:
            exceptions += 1
            first_error = first_error or f"{type(error).__name__}: {error}"
        frames += 1
        current_rss = _get_process_rss_mb()
        if current_rss is not None and (peak_rss is None or current_rss > peak_rss):
            peak_rss = current_rss
        if target_fps is not None:
            delay = start + frames / target_fps - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        elapsed = time.perf_counter() - start
    end_rss = _get_process_rss_mb()
    if end_rss is not None and (peak_rss is None or end_rss > peak_rss):
        peak_rss = end_rss
    return {
        "num_frames": frames,
        "frames_processed": successful,
        "exceptions": exceptions,
        "zero_exceptions": exceptions == 0,
        "first_error": first_error,
        "actual_fps": successful / elapsed if elapsed > 0 else 0.0,
        "elapsed_sec": elapsed,
        "rss_mb": {
            "start": start_rss,
            "peak": peak_rss,
            "end": end_rss,
            "growth": round(end_rss - start_rss, 3)
            if start_rss is not None and end_rss is not None
            else None,
        },
    }


def _summarize_latencies(stats: dict[str, list[float]]) -> dict:
    return {
        key: {
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "mean": float(np.mean(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }
        if values
        else dict.fromkeys(("p50", "p95", "mean", "min", "max"))
        for key, values in stats.items()
    }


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


def make_mocap_person(
    pose_kind: str,
    center_x_m: float = 1.60,
    base_y_m: float = 0.0,
    person_conf: float = 0.96,
    kpt_conf: float = 0.95,
    person_index: int = 0,
) -> PersonPose:
    """Synthesize a physically scaled COCO-17 human skeleton in mocap_world (meters, y-up)."""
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
        pts[8] = [center_x_m + 0.26, base_y_m + 1.56]  # right_elbow
        pts[10] = [center_x_m + 0.24, base_y_m + 1.82]  # right_wrist
    elif pose_kind == "handover_reach":
        pts[7] = [center_x_m - 0.48, base_y_m + 1.38]  # left_elbow
        pts[9] = [center_x_m - 0.78, base_y_m + 1.36]  # left_wrist
    elif pose_kind == "approaching_workspace":
        pts[:, 0] += 0.65 - center_x_m
    elif pose_kind == "low_confidence":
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark O-38 intent recognition latency and write SOW JSON record"
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-name", choices=["rule_based", "placeholder"])
    parser.add_argument("--num-frames", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--output-json", type=Path, required=True)
    _add_measurement_options(parser)
    args = parser.parse_args()
    _validate_measurement_options(parser, args)

    config = load_config(args.config)
    if args.model_name:
        config["model_name"] = args.model_name

    processor = O38IntentProcessor(config)
    precomputed = []
    for label, pose_kind, x_m, validity, reason in DEFAULT_HRC_SCENARIO:
        persons = [] if pose_kind == "missing" else [make_mocap_person(pose_kind, center_x_m=x_m)]
        precomputed.append((label, persons_to_arrow(persons), validity, reason))

    stats = {"infer_ms": [], "total_ms": []}
    validity_counts = Counter()
    intent_counts = Counter()
    samples = []

    def cycle(idx: int) -> None:
        label, payload, in_val, in_reason = precomputed[idx % len(precomputed)]
        in_meta = build_metadata(
            frame_id="mocap_world",
            stamp_ns=time.time_ns(),
            header_seq=idx + 1,
            source="mocap_benchmark",
            validity=in_val,
            reason=in_reason,
            extra={"y_up": True, "robot_x_m": 0.0, "robot_y_m": 1.10},
        )
        out_arr, out_meta = processor.process_keypoints_event(payload, in_meta)
        if out_meta["validity"] == "rejected":
            raise RuntimeError(out_meta["reason"])
        if idx < args.warmup:
            return
        stats["infer_ms"].append(float(out_meta["infer_ms"]))
        stats["total_ms"].append(float(out_meta["total_ms"]))
        validity_counts[out_meta["validity"]] += 1
        pred = arrow_to_intent(out_arr)
        intent_counts[pred.intent_class] += 1
        if len(samples) < len(precomputed):
            samples.append(
                {
                    "scenario_step": label,
                    "metadata": out_meta,
                    "prediction": {
                        "intent": pred.intent_class,
                        "intent_class": pred.intent_class,
                        "scores": list(pred.scores),
                        "window_start_ns": pred.window_start_ns,
                        "confidence": round(pred.confidence, 4),
                        "planner_action": pred.planner_action,
                        "model_name": pred.model_name,
                        "evidence": pred.evidence,
                    },
                }
            )

    measurement = _measure(
        cycle,
        args.consecutive_runs or args.num_frames,
        warmup=args.warmup,
        duration_sec=args.duration_sec,
        target_fps=args.target_fps,
    )
    try:
        dora_version = version("dora-rs")
    except PackageNotFoundError:
        dora_version = None

    record = {
        "command": [sys.executable, *sys.argv],
        "config": config,
        "model_name": processor.model.model_name,
        "model_version": processor.model.model_version,
        "environment": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "dora": dora_version,
        },
        **measurement,
        "warmup": args.warmup,
        "input_manifest": [
            {"step": label, "in_validity": in_val} for label, _, in_val, _ in precomputed
        ],
        "validity_counts": dict(validity_counts),
        "intent_counts": dict(intent_counts),
        "sample_outputs": samples,
        "latencies": _summarize_latencies(stats),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return int(not measurement["zero_exceptions"])


if __name__ == "__main__":
    raise SystemExit(main())
