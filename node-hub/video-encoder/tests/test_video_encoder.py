"""Check that every supported image input is recorded with its size and colour."""

import cv2
import numpy as np
import pyarrow as pa
import pytest

from video_encoder import main as encoder

WIDTH, HEIGHT = 32, 16
BLUE = np.full((HEIGHT, WIDTH, 3), (200, 40, 30), np.uint8)  # BGR


def image_event(encoding):
    """Build the image input: a struct, or flat bytes as opencv-video-capture sends."""
    if encoding == "struct":
        fields = {"width": WIDTH, "height": HEIGHT, "channels": 3}
        value = pa.array([{**fields, "data": BLUE.ravel()}])
        return {"type": "INPUT", "id": "image", "value": value, "metadata": {}}

    image = BLUE
    if encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif encoding == "yuv420":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420)
    elif encoding != "bgr8":
        _, image = cv2.imencode("." + encoding, image)
    metadata = {"encoding": encoding, "width": WIDTH, "height": HEIGHT}
    value = pa.array(image.ravel())
    return {"type": "INPUT", "id": "image", "value": value, "metadata": metadata}


@pytest.mark.parametrize(
    "encoding", ["struct", "bgr8", "rgb8", "yuv420", "jpeg", "png"],
)
def test_recorded_frame_matches_input(tmp_path, monkeypatch, encoding):
    """Record one frame and compare the written PNG with the image that was sent."""

    class FakeNode:
        """Supply one episode start and one image, in place of a dora node."""

        def __init__(self, _name):
            pass

        def __iter__(self):
            yield {"type": "INPUT", "id": "episode_index", "value": pa.array([1])}
            yield image_event(encoding)

        def dataflow_id(self):
            return "dataflow"

        def send_output(self, *_):
            pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VIDEO_NAME", "cam")
    monkeypatch.setenv("FPS", "30")
    monkeypatch.setattr("sys.argv", ["video-encoder"])
    monkeypatch.setattr(encoder, "Node", FakeNode)

    encoder.main()

    frame = cv2.imread("out/dataflow/videos/cam_episode_000001/frame_000000.png")
    np.testing.assert_allclose(frame.astype(int), BLUE, atol=4)
