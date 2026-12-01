"""Tests for the image dispatch loop."""

import json
from collections import deque

import pyarrow as pa
import pytest

from dora_rcdl_detector.images import run_images


class FakeNode:
    """A Dora node that replays `events` and records the outputs."""

    def __init__(self, events):
        """Queue the events to replay."""
        self.events = deque(events)
        self.outputs = []

    def next(self):
        """Return the next event, or `None` once all are replayed."""
        return self.events.popleft() if self.events else None

    try_recv = next

    def send_output(self, name, payload, metadata=None):
        """Record an output."""
        self.outputs.append((name, payload, metadata))


def image(stream):
    """Return a 1x1 bgr8 image input event from `stream`."""
    return {"type": "INPUT", "id": "image", "value": pa.array([0, 0, 0], type=pa.uint8()),
            "metadata": {"width": 1, "height": 1, "encoding": "bgr8", "stream_id": stream}}


class Worker:
    """A detector that finds nothing, or always fails."""

    def __init__(self, failing=False):
        """Queue the events to replay."""
        self.failing = failing

    def infer(self, frame):
        """Return no detections, or raise like a hardware failure."""
        if self.failing:
            raise RuntimeError("vendor failure")
        return []


def test_preserves_real_camera_stream_id():
    """Detections keep the `stream_id` of the camera that sent the image."""
    node = FakeNode([image("front_left"), {"type": "STOP"}])
    run_images(node, lambda _: Worker(), 1, 2, "fifo", 1_000_000_000, False)
    assert [(name, metadata["stream_id"]) for name, _, metadata in node.outputs] == [
        ("bbox", "front_left"),
    ]


def test_hardware_failure_emits_failure_count_separately():
    """A failed inference is counted as failed in the metrics, not completed."""
    node = FakeNode([image("primary"), {"type": "STOP"}])
    with pytest.raises(RuntimeError, match="vendor failure"):
        run_images(node, lambda _: Worker(failing=True), 1, 2, "fifo", 1_000_000_000, True)
    assert [name for name, _, _ in node.outputs] == ["metrics"]
    summary = json.loads(node.outputs[0][1][0].as_py())
    assert summary["streams"]["primary"]["failed"] == 1
    assert summary["streams"]["primary"].get("completed", 0) == 0


def test_image_mode_explicitly_rejects_video_wiring():
    """Wiring the video input in image mode is an error that names MODE."""
    node = FakeNode([{"type": "INPUT", "id": "video"}, {"type": "STOP"}])
    with pytest.raises(ValueError, match="MODE=image"):
        run_images(node, lambda _: Worker(), 1, 1, "fifo", 1_000_000_000, False)
