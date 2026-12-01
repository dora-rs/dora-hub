"""Arrow messages shared by the detector nodes."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pyarrow as pa


@dataclass(frozen=True, slots=True)
class ImageFrame:
    """A decoded image: `height`×`width`×3 pixels, their encoding and input metadata."""

    pixels: np.ndarray
    encoding: str
    metadata: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Detection:
    """One detected box in image pixel coordinates (`xyxy`), with its score and label."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    label: str


@dataclass(frozen=True, slots=True)
class VideoResult:
    """The detections for one decoded video frame, with its index and timestamp."""

    detections: Sequence[Detection]
    frame_index: int
    pts_us: int | None


BOX_TYPE = pa.struct([
    ("bbox", pa.list_(pa.float64())),
    ("conf", pa.list_(pa.float64())),
    ("labels", pa.list_(pa.string())),
])


def decode_image(value: pa.Array, metadata: Mapping[str, object]) -> ImageFrame:
    """Decode an `image` input into an `ImageFrame` without copying the pixels.

    Args:
        value: A flat Arrow UInt8 array of `height * width * 3` pixels.
        metadata: The input metadata. It must carry positive integer `height`
            and `width` and an `encoding` of `rgb8` or `bgr8`.

    Returns:
        The pixels as a `(height, width, 3)` array, with the encoding and a
        read-only copy of the metadata.

    Raises:
        ValueError: If the metadata or the payload does not match the contract.

    """
    dimensions = []
    for field in ("height", "width"):
        size = metadata.get(field)
        if type(size) is not int or size < 1:
            raise ValueError(f"{field} must be a positive integer")
        dimensions.append(size)

    encoding = metadata.get("encoding")
    if encoding not in ("rgb8", "bgr8"):
        raise ValueError("encoding must be rgb8 or bgr8")
    if not isinstance(value, pa.Array) or value.type != pa.uint8():
        raise ValueError("image payload must be an Arrow UInt8 array")
    if value.null_count:
        raise ValueError("image payload contains null pixels")

    height, width = dimensions
    if len(value) != height * width * 3:
        raise ValueError(f"image length does not match {width}×{height}×3")
    pixels = value.to_numpy(zero_copy_only=True).reshape(height, width, 3)
    return ImageFrame(pixels, encoding, MappingProxyType(dict(metadata)))


def encode_boxes(
    boxes: Sequence[Detection], metadata: Mapping[str, object],
) -> tuple[pa.StructArray, dict[str, object]]:
    """Encode detections as the Dora YOLO bounding-box payload.

    Args:
        boxes: The detections to send.
        metadata: The metadata of the input the detections belong to.

    Returns:
        A one-row struct array with flat `bbox` (`xyxy`), `conf` and `labels`
        lists, and the input metadata with `format` and `primitive` added.

    """
    coordinates = []
    confidence = []
    labels = []
    for box in boxes:
        coordinates.extend((box.x1, box.y1, box.x2, box.y2))
        confidence.append(box.confidence)
        labels.append(box.label)

    payload = pa.array(
        [{"bbox": coordinates, "conf": confidence, "labels": labels}], type=BOX_TYPE,
    )
    return payload, {**metadata, "format": "xyxy", "primitive": "boxes2d"}
