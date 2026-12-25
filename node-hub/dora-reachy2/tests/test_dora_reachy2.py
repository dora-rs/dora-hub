"""TODO: Add docstring."""

from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from dora_reachy2 import camera

# import pytest


def test_depth_is_uint16_millimeters(monkeypatch):
    """Depth goes out as the robot sends it, in the format other nodes read."""
    color = np.zeros((2, 3, 3), dtype=np.uint8)
    depth = np.array([[0, 500, 1000], [1500, 2000, 65535]], dtype=np.uint16)
    k = np.array([[600.0, 0, 1], [0, 600.0, 1], [0, 0, 1]])
    cameras = SimpleNamespace(
        teleop=SimpleNamespace(get_frame=lambda **_: (color, 0)),
        depth=SimpleNamespace(
            get_frame=lambda: (color, 0),
            get_depth_frame=lambda: (depth, 0),
            get_parameters=lambda **_: (2, 3, "", None, k, None, None),
        ),
    )
    sent = {}

    class FakeNode:
        def __iter__(self):
            return iter([{"type": "INPUT", "id": "tick"}])

        def send_output(self, output_id, data, metadata):
            sent[output_id] = (data, metadata)

    monkeypatch.setattr(camera, "ReachySDK", lambda _: SimpleNamespace(cameras=cameras))
    monkeypatch.setattr(camera, "Node", FakeNode)
    camera.main()

    data, metadata = sent["depth"]
    assert data.type == pa.uint16()
    assert data.to_pylist() == [0, 500, 1000, 1500, 2000, 65535]
    assert metadata["encoding"] == "mono16"


# def test_import_camera_main():
#     from dora_reachy2.camera import main

#     # Check that everything is working, and catch dora Runtime Exception as we're not running in a dora dataflow.
#     with pytest.raises(RuntimeError):
#         main()


# def test_import_head_main():
#     from dora_reachy2.head import main

#     # Check that everything is working, and catch dora Runtime Exception as we're not running in a dora dataflow.
#     with pytest.raises(RuntimeError):
#         main()


# def test_import_left_arm_main():
#     from dora_reachy2.left_arm import main

#     # Check that everything is working, and catch dora Runtime Exception as we're not running in a dora dataflow.
#     with pytest.raises(RuntimeError):
#         main()


# def test_import_right_arm_main():
#     from dora_reachy2.right_arm import main

#     # Check that everything is working, and catch dora Runtime Exception as we're not running in a dora dataflow.
#     with pytest.raises(RuntimeError):
#         main()
