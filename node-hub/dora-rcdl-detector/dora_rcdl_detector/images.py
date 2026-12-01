"""Dispatch raw Dora images to workers that each own one RKNN context."""

import json
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic_ns, process_time_ns, sleep

import pyarrow as pa
from dora_vision_common.contract import decode_image, encode_boxes
from dora_vision_common.scheduler import Job, OrderedResults, Scheduler


def run_images(node, worker_factory, workers, capacity, policy, deadline_ns, report):
    """Detect objects in `image` inputs until the input closes or the node stops.

    Images queue per `stream_id` metadata and are dispatched to `workers`
    detectors, each made by `worker_factory(core)`. Detections go out on
    `bbox` in arrival order per stream. With `report`, a JSON summary of the
    per-stream counters goes out on `metrics` at the end.

    Raises:
        RuntimeError: If an inference fails, after the in-flight ones finish.
        ValueError: If the `video` input is wired in image mode.

    """
    scheduler = Scheduler(capacity, policy)
    results = OrderedResults()
    context = threading.local()
    core_indices = iter(range(workers))
    counters = defaultdict(Counter)
    npu_samples = []
    load_path = next(iter(Path("/sys/class/devfreq").glob("*.npu/load")), None)
    started = monotonic_ns()
    cpu_started = process_time_ns()
    sample_at = started
    next_sequence = 0
    closing = False
    failure = None

    def initialize():
        context.detector = worker_factory(next(core_indices))

    def infer(job):
        return context.detector.infer(job.frame)

    with ThreadPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        while True:
            for job, future in results.ready():
                try:
                    boxes = future.result()
                except Exception as exc:
                    counters[job.stream_id]["failed"] += 1
                    if failure is None:
                        failure = exc
                        closing = True
                        for discarded in scheduler.discard_pending():
                            counters[discarded.stream_id]["cancelled"] += 1
                    continue
                payload, metadata = encode_boxes(boxes, job.frame.metadata)
                node.send_output("bbox", payload, metadata)
                counters[job.stream_id]["completed"] += 1

            now = monotonic_ns()
            if report and load_path is not None and now >= sample_at:
                sample_at = now + 100_000_000
                try:
                    npu_samples.append(int(load_path.read_text().split("@")[0]))
                except (OSError, ValueError):
                    load_path = None

            while len(results) < workers:
                job, expired = scheduler.take(monotonic_ns())
                for item in expired:
                    counters[item.stream_id]["expired"] += 1
                if job is None:
                    break
                results.add(job, pool.submit(infer, job))

            if closing:
                if not results:
                    break
                # Wait without admitting further images once the input closes.
                sleep(.002)
                continue

            event = node.try_recv() if results else node.next()
            if event is None:
                if results:
                    sleep(.002)
                else:
                    closing = True
                continue
            kind = event["type"]
            if kind == "STOP" or (kind == "INPUT_CLOSED" and event["id"] == "image"):
                closing = True
            elif kind == "ERROR":
                raise RuntimeError(event["error"])
            elif kind in {"INPUT", "INPUT_CLOSED"} and event["id"] == "video":
                raise ValueError("MODE=image requires the image port. Set MODE=video to use video.")
            elif kind == "INPUT" and event["id"] == "image":
                metadata = event["metadata"]
                if metadata.get("eos") is True:
                    closing = True
                    continue
                frame = decode_image(event["value"], metadata)
                received = monotonic_ns()
                stream = metadata.get("stream_id", "primary")
                captured = metadata.get("capture_time_ns")
                cutoff = captured if type(captured) is int and 0 < captured <= received else received
                job = Job(stream, next_sequence, received, cutoff + deadline_ns, frame)
                next_sequence += 1
                dropped = scheduler.put(job)
                counters[stream]["received"] += 1
                if dropped is not None:
                    counters[dropped.stream_id]["displaced"] += 1

    if report:
        seconds = (monotonic_ns() - started) / 1e9
        process_cpu = (process_time_ns() - cpu_started) / 1e9
        stats = {"streams": counters, "policy": policy, "workers": workers, "seconds": seconds,
                 "node_cpu_pct": round(100 * process_cpu / seconds, 1),
                 "npu_load_percent_samples": npu_samples}
        node.send_output("metrics", pa.array([json.dumps(stats)]))
    if failure is not None:
        raise RuntimeError(f"RCDL image inference failed: {failure}") from failure
