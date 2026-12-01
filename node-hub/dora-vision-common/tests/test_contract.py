"""Tests for the image and bounding-box contract."""

import pyarrow as pa
import pytest

from dora_vision_common.contract import Detection, decode_image, encode_boxes


def image_metadata():
    """Return valid metadata for a 2x1 bgr8 image."""
    return {"width": 2, "height": 1, "encoding": "bgr8",
            "frame_id": 8, "stream_id": "primary", "capture_time_ns": 1234}


def test_image_preserves_metadata():
    """A valid image decodes without copying and keeps its metadata."""
    value = pa.array([1, 2, 3, 4, 5, 6], type=pa.uint8())
    frame = decode_image(value, image_metadata())
    assert frame.pixels.shape == (1, 2, 3)
    assert frame.pixels.tolist() == [[[1, 2, 3], [4, 5, 6]]]
    assert frame.metadata == image_metadata()
    assert frame.encoding == "bgr8"


@pytest.mark.parametrize("case, field", [
    ("short", "length"), ("wrong_type", "UInt8"), ("null", "null"),
    ("missing", "width"), ("bad_encoding", "encoding"), ("negative", "height"),
])
def test_rejects_bad_image(case, field):
    """Each invalid size, encoding or payload is rejected naming the problem."""
    metadata = image_metadata()
    pixels = [1, 2, 3, 4, 5, 6]
    value_type = pa.uint8()
    if case == "short":
        pixels.pop()
    elif case == "wrong_type":
        value_type = pa.int16()
    elif case == "null":
        pixels[0] = None
    elif case == "missing":
        del metadata["width"]
    elif case == "bad_encoding":
        metadata["encoding"] = "nv12"
    elif case == "negative":
        metadata["height"] = -1
    with pytest.raises(ValueError, match=field):
        decode_image(pa.array(pixels, type=value_type), metadata)


def test_yolo_box_roundtrip():
    """Detections, and no detections, encode to the flat Dora YOLO box payload."""
    value, metadata = encode_boxes([Detection(1, 2, 3, 4, 0.75, "bus")], image_metadata())
    assert value.to_pylist() == [{"bbox": [1., 2., 3., 4.], "conf": [0.75], "labels": ["bus"]}]
    assert metadata == {**image_metadata(), "format": "xyxy", "primitive": "boxes2d"}
    empty, _ = encode_boxes([], metadata)
    assert empty.type == value.type
    assert empty.to_pylist() == [{"bbox": [], "conf": [], "labels": []}]
