"""Test module for dora_mediapipe package."""

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

from dora_mediapipe import main as node_main

WIDTH, HEIGHT = 64, 48


def test_import_main():
    """Test importing and running the main function."""
    # Check that everything is working, and catch Dora RuntimeError
    # as we're not running in a Dora dataflow.
    with pytest.raises(RuntimeError):
        node_main.main()


@pytest.mark.parametrize("focal_key", ["focal", "focal_length"])
def test_points3d_uses_camera_focal_length(monkeypatch, focal_key):
    """A landmark at a known pixel and depth lands on the expected 3D point."""
    landmark = SimpleNamespace(x=0.75, y=0.75)  # pixel (48, 36)
    results = SimpleNamespace(pose_landmarks=[[landmark]])
    landmarker = SimpleNamespace(detect_for_video=lambda *_: results)
    monkeypatch.setattr(node_main, "load_landmarker", lambda: landmarker)
    monkeypatch.setattr(node_main.mp, "Image", lambda **_: None)

    size = {"width": WIDTH, "height": HEIGHT}
    depth = {
        "type": "INPUT",
        "id": "depth",
        "value": pa.array(np.full(WIDTH * HEIGHT, 2000, dtype=np.uint16)),
        "metadata": {
            **size,
            "encoding": "mono16",
            "resolution": [32, 24],
            focal_key: [100, 100],
        },
    }
    image = {
        "type": "INPUT",
        "id": "image",
        "value": pa.array(np.zeros(WIDTH * HEIGHT * 3, dtype=np.uint8)),
        "metadata": {**size, "encoding": "rgb8"},
    }
    sent = {}

    class FakeNode:
        def __iter__(self):
            return iter([depth, image])

        def send_output(self, output_id, data, metadata):
            sent[output_id] = data.to_pylist()

    monkeypatch.setattr(node_main, "Node", FakeNode)
    node_main.main()

    # 2 m away: 12 px down and 16 px right of the center, with a 100 px focal length.
    assert sent["points3d"] == pytest.approx([0.24, -0.32, 2.0])
