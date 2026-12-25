"""TODO: Add docstring."""

import importlib
import os
import sys

import numpy as np
import pyarrow as pa
import pytest
from sam2.sam2_image_predictor import SAM2ImagePredictor

CI = os.getenv("CI", "false") in ["True", "true"]


def test_import_main():
    """TODO: Add docstring."""
    if CI:
        # Skip test as test requires Nvidia GPU
        return

    from dora_sam2.main import main

    # Check that everything is working, and catch dora Runtime Exception as we're not running in a dora dataflow.
    with pytest.raises(RuntimeError):
        main()


def test_accepts_yolo_boxes(monkeypatch):
    """Boxes with dora-yolo's metadata give masks, and no detections give none."""
    image = pa.array(np.zeros(4 * 6 * 3, dtype=np.uint8))
    size = {"encoding": "rgb8", "width": 6, "height": 4}

    def boxes(bbox, labels):
        value = pa.array([{"bbox": np.array(bbox, dtype=np.float32), "labels": labels}])
        metadata = {**size, "format": "xyxy", "primitive": "boxes2d"}
        return {"type": "INPUT", "id": "boxes2d", "value": value, "metadata": metadata}

    events = [
        boxes([0, 0, 2, 2], ["cat"]),  # no image yet, skipped
        {"type": "INPUT", "id": "image", "value": image, "metadata": size},
        boxes([0, 0, 2, 2, 1, 1, 5, 3], ["cat", "dog"]),
        boxes([], []),
    ]
    sent = []

    class FakePredictor:
        def set_image(self, image):
            assert image.size == (6, 4)

        def predict(self, box, **_):
            shape = (len(box), 1, 4, 6)
            return np.ones(shape), np.ones(len(box)), np.ones(shape)

    class FakeNode:
        def __iter__(self):
            return iter(events)

        def send_output(self, output_id, data, metadata):
            sent.append((output_id, len(data), metadata.get("image_id")))

    monkeypatch.setattr(
        SAM2ImagePredictor, "from_pretrained", lambda *_: FakePredictor()
    )
    monkeypatch.delitem(sys.modules, "dora_sam2.main", raising=False)
    node_main = importlib.import_module("dora_sam2.main")
    monkeypatch.setattr(node_main, "Node", FakeNode)
    node_main.main()
    del sys.modules["dora_sam2.main"]  # it holds the fake predictor

    assert sent == [("masks", 2 * 4 * 6, "image"), ("masks", 0, None)]
