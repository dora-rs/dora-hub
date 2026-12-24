"""Arrow payload schemas and multi-protocol codecs aligned with dora-hub & DORA_NAV.

Supports:
- Image: raw rgb8/bgr8/mono8 and compressed jpeg/png/bmp/webp (dora-pyrealsense & dora-pyorbbecksdk)
- Depth: uint16 mm (dora-pyrealsense) and float32 m (dora-pyorbbecksdk)
- PointCloud: flat float32 xyz/xyzi (dora-rerun), StructArray xyz+rgb, DORA_NAV FLIO v1, DORA_NAV XYZI
- BBox2D: dora-yolo StructArray (xyxy/xywh), dora-object-to-pose flat int64/float32, JSON fallback
- Detections3D: typed Arrow StructArray + optional dora-rerun boxes3d projection
- LaserScan: typed Arrow StructArray (full ROS 2 sensor_msgs/LaserScan fields) + optional JSON mode
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa

# ---------------------------------------------------------------------------
# Typed Arrow schemas (deterministic even when arrays have 0 elements)
# ---------------------------------------------------------------------------

BBOX2D_BATCH_TYPE = pa.struct(
    [
        pa.field("bbox", pa.list_(pa.float32())),
        pa.field("conf", pa.list_(pa.float32())),
        pa.field("labels", pa.list_(pa.string())),
    ]
)

DETECTION3D_TYPE = pa.struct(
    [
        pa.field("label", pa.string()),
        pa.field("confidence", pa.float32()),
        pa.field("x", pa.float32()),
        pa.field("y", pa.float32()),
        pa.field("z", pa.float32()),
        pa.field("size_x", pa.float32()),
        pa.field("size_y", pa.float32()),
        pa.field("size_z", pa.float32()),
        pa.field("bbox_x1", pa.float32()),
        pa.field("bbox_y1", pa.float32()),
        pa.field("bbox_x2", pa.float32()),
        pa.field("bbox_y2", pa.float32()),
        pa.field("valid_depth_points", pa.int32()),
        pa.field("valid_depth_ratio", pa.float32()),
        pa.field("item_validity", pa.string()),
        pa.field("item_reason", pa.string()),
    ]
)

RERUN_BOXES3D_TYPE = pa.struct(
    [
        pa.field("bbox", pa.list_(pa.float32())),
        pa.field("labels", pa.list_(pa.string())),
    ]
)

POINTCLOUD_XYZRGB_TYPE = pa.struct(
    [
        pa.field("points", pa.list_(pa.float32())),
        pa.field("colors", pa.list_(pa.uint8())),
    ]
)

LASERSCAN_TYPE = pa.struct(
    [
        pa.field("angle_min", pa.float32()),
        pa.field("angle_max", pa.float32()),
        pa.field("angle_increment", pa.float32()),
        pa.field("time_increment", pa.float32()),
        pa.field("scan_time", pa.float32()),
        pa.field("range_min", pa.float32()),
        pa.field("range_max", pa.float32()),
        pa.field("ranges", pa.list_(pa.float32())),
        pa.field("intensities", pa.list_(pa.float32())),
    ]
)

# COCO-17 canonical keypoint names (aligned with Ultralytics YOLO26-pose O-39)
COCO17_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

KEYPOINTS_TYPE = pa.struct(
    [
        pa.field("source_type", pa.string()),  # "yolo_pose_2d" | "mocap_3d"
        pa.field("person_id", pa.int32()),
        pa.field("dims", pa.int32()),  # 2 for 2D pixel coords, 3 for 3D meters
        pa.field("coords", pa.list_(pa.float32())),  # flattened K*dims
        pa.field("confidences", pa.list_(pa.float32())),  # K values in [0, 1]
        pa.field("names", pa.list_(pa.string())),  # K keypoint names
    ]
)

INTENT_RESULT_TYPE = pa.struct(
    [
        pa.field("intent", pa.string()),  # pause | cooperate | yield | idle | unknown | none
        pa.field("confidence", pa.float32()),  # [0.0, 1.0]
        pa.field(
            "suggested_action", pa.string()
        ),  # pause | cooperate | yield | continue | hold_safe
        pa.field("recognizer", pa.string()),  # registered model name (e.g. rule_v1 | stub_v1)
        pa.field("recognizer_version", pa.string()),
        pa.field("source_type", pa.string()),  # yolo_pose_2d | mocap_3d
        pa.field("visible_keypoints", pa.int32()),
        pa.field("mean_keypoint_conf", pa.float32()),
        pa.field("explanation", pa.string()),
    ]
)

FLIO_HEADER_FMT = "<4sBBBBHHIdIIB7x"
FLIO_HEADER_SIZE = struct.calcsize(FLIO_HEADER_FMT)  # 40 bytes
FLIO_POINT_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("time", "<f4"),
        ("ring", "<u2"),
        ("reserved", "<u2"),
    ]
)

DORA_NAV_XYZI_HEADER_FMT = "<IId"
DORA_NAV_XYZI_HEADER_SIZE = struct.calcsize(DORA_NAV_XYZI_HEADER_FMT)  # 16 bytes


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BBox2D:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    label: str


@dataclass
class Detection3D:
    label: str
    confidence: float
    x: float
    y: float
    z: float
    size_x: float
    size_y: float
    size_z: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    valid_depth_points: int
    valid_depth_ratio: float
    item_validity: str = "ok"
    item_reason: str = ""


@dataclass
class LaserScan:
    angle_min: float
    angle_max: float
    angle_increment: float
    time_increment: float
    scan_time: float
    range_min: float
    range_max: float
    ranges: np.ndarray  # float32 1D
    intensities: np.ndarray  # float32 1D


@dataclass
class KeypointsFrame:
    source_type: str  # "yolo_pose_2d" | "mocap_3d"
    person_id: int
    dims: int  # 2 or 3
    coords: np.ndarray  # (K, dims) float32
    confidences: np.ndarray  # (K,) float32
    names: list[str]
    stamp_ns: int = 0


@dataclass
class IntentResult:
    intent: str
    confidence: float
    suggested_action: str
    recognizer: str
    recognizer_version: str
    source_type: str
    visible_keypoints: int
    mean_keypoint_conf: float
    explanation: str = ""


# ---------------------------------------------------------------------------
# Image codec
# ---------------------------------------------------------------------------


def encode_image(image: np.ndarray, encoding: str = "bgr8") -> pa.Array:
    """Encode an HxWxC or HxW uint8 image into a flat uint8 Arrow array."""
    enc = encoding.lower()
    if enc in ("bgr8", "rgb8", "mono8"):
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        return pa.array(arr.ravel(), type=pa.uint8())
    if enc in ("jpeg", "jpg", "png", "bmp", "webp"):
        import cv2

        ok, buf = cv2.imencode(f".{enc}", image)
        if not ok:
            raise ValueError(f"Failed to encode image as {enc}")
        return pa.array(buf.ravel(), type=pa.uint8())
    raise ValueError(f"Unsupported image encoding: {encoding}")


def parse_finite_float(value: Any, *, name: str = "parameter") -> float:
    """Strictly parse a finite float, rejecting booleans, NaN, Inf, and non-numeric values."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid {name}: boolean value {value!r} is not allowed")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name}: expected finite number, got {value!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"Invalid {name}: non-finite value {value!r}")
    return fv


def parse_nonneg_int(value: Any, *, name: str = "count") -> int:
    """Strictly parse a finite non-negative integer, rejecting booleans, NaN/Inf, and fractions."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid {name}: boolean value {value!r} is not allowed")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
    elif isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError(f"Invalid {name}: non-finite value {value!r}")
        if not fv.is_integer():
            raise ValueError(f"Invalid {name}: non-integer value {value!r}")
        iv = int(fv)
    elif isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError(f"Invalid {name}: empty string")
        try:
            iv = int(s)
        except ValueError as exc:
            raise ValueError(f"Invalid {name}: non-integer string {value!r}") from exc
    else:
        raise ValueError(f"Invalid {name}: expected non-negative integer, got {value!r}")
    if iv < 0:
        raise ValueError(f"Invalid {name}: must be non-negative, got {iv}")
    return iv


def parse_positive_int(value: Any, *, name: str = "dimension") -> int:
    """Strictly parse a finite positive integer, rejecting booleans, NaN/Inf, and fractions."""
    iv = parse_nonneg_int(value, name=name)
    if iv <= 0:
        raise ValueError(f"Invalid {name}: must be positive, got {iv}")
    return iv


def _resolve_dimension(
    meta: dict[str, Any],
    key: str,
    fallback: int | None,
    *,
    kind: str,
) -> int:
    """Resolve an image/depth dimension from metadata (strictly validated) or fallback."""
    if key in meta and meta[key] is not None:
        return parse_positive_int(meta[key], name=f"{kind} {key}")
    if fallback is not None:
        return parse_positive_int(fallback, name=f"{kind} {key}")
    raise ValueError(f"Invalid {kind} dimensions: missing {key}")


def decode_image(
    data: pa.Array | np.ndarray,
    metadata: dict[str, Any] | None = None,
    *,
    fallback_width: int | None = None,
    fallback_height: int | None = None,
    fallback_encoding: str = "bgr8",
) -> tuple[np.ndarray, str]:
    """Decode a Dora Arrow image payload into an HxWxC (or HxW) uint8 numpy array.

    Returns (image_array, decoded_encoding) where decoded_encoding is 'bgr8', 'rgb8', or 'mono8'.
    """
    meta = metadata or {}
    if isinstance(data, pa.Array):
        if len(data) == 0:
            raise ValueError("Empty image payload")
        if data.null_count > 0:
            raise ValueError(f"Image payload contains {data.null_count} null elements")
        if not pa.types.is_uint8(data.type):
            raise ValueError(f"Unsupported Arrow image dtype '{data.type}'; expected uint8")
        raw = data.to_numpy(zero_copy_only=False)
    else:
        raw = np.asarray(data)
        if raw.size == 0:
            raise ValueError("Empty image payload")
        if raw.dtype != np.uint8:
            raise ValueError(f"Unsupported image dtype '{raw.dtype}'; expected uint8")

    encoding = str(meta.get("encoding", fallback_encoding)).lower()

    if encoding in ("jpeg", "jpg", "jpe", "png", "bmp", "webp"):
        import cv2

        buf = np.ascontiguousarray(raw, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"cv2.imdecode failed for encoding='{encoding}'")
        if img.dtype != np.uint8:
            raise ValueError(
                f"Unsupported decoded image dtype '{img.dtype}' for encoding='{encoding}'; "
                "expected 8-bit uint8"
            )
        if img.ndim == 2:
            out_enc = "mono8"
        elif img.ndim == 3 and img.shape[2] == 3:
            out_enc = "bgr8"
        else:
            ch = int(img.shape[2]) if img.ndim == 3 else 0
            raise ValueError(
                f"Unsupported decoded image layout shape={img.shape} (channels={ch}) "
                f"for encoding='{encoding}'; expected 1-channel mono8 or 3-channel bgr8"
            )
        if "width" in meta and meta["width"] is not None:
            mw = parse_positive_int(meta["width"], name="image width")
            if mw != int(img.shape[1]):
                raise ValueError(
                    f"Image dimension mismatch: metadata width={mw} != decoded width={img.shape[1]}"
                )
        if "height" in meta and meta["height"] is not None:
            mh = parse_positive_int(meta["height"], name="image height")
            if mh != int(img.shape[0]):
                raise ValueError(
                    f"Image dimension mismatch: metadata height={mh} != decoded height={img.shape[0]}"
                )
        return img, out_enc

    width = _resolve_dimension(meta, "width", fallback_width, kind="image")
    height = _resolve_dimension(meta, "height", fallback_height, kind="image")

    if encoding in ("bgr8", "rgb8"):
        expected = width * height * 3
        if raw.size != expected:
            raise ValueError(
                f"Image size mismatch: got {raw.size} bytes, expected {expected} ({width}x{height}x3)"
            )
        return raw.astype(np.uint8, copy=False).reshape((height, width, 3)), encoding

    if encoding == "mono8":
        expected = width * height
        if raw.size != expected:
            raise ValueError(f"Mono8 size mismatch: got {raw.size}, expected {expected}")
        return raw.astype(np.uint8, copy=False).reshape((height, width)), "mono8"

    raise ValueError(f"Unsupported image encoding: {encoding}")


# ---------------------------------------------------------------------------
# Depth codec
# ---------------------------------------------------------------------------


def decode_depth(
    data: pa.Array | np.ndarray,
    metadata: dict[str, Any] | None = None,
    *,
    fallback_width: int | None = None,
    fallback_height: int | None = None,
    depth_scale: float = 0.001,
) -> tuple[np.ndarray, str]:
    """Decode a depth frame (RealSense uint16 mm or Orbbec float32 m) into float32 meters (HxW).

    Returns (depth_meters_2d, source_dtype_name).
    """
    meta = metadata or {}
    null_mask: np.ndarray | None = None
    if isinstance(data, pa.Array):
        pa_type = data.type
        if len(data) == 0:
            raise ValueError("Empty depth payload")
        is_int_type = pa.types.is_integer(pa_type)
        is_float_type = pa.types.is_floating(pa_type)
        if not (is_int_type or is_float_type):
            raise ValueError(f"Unsupported Arrow depth dtype: {pa_type}")
        width = _resolve_dimension(meta, "width", fallback_width, kind="depth")
        height = _resolve_dimension(meta, "height", fallback_height, kind="depth")
        expected_elems = width * height
        if len(data) != expected_elems:
            raise ValueError(
                f"Depth size mismatch: got {len(data)} elements, expected {expected_elems} ({width}x{height})"
            )
        if data.null_count > 0:
            null_mask = data.is_null().to_numpy(zero_copy_only=False).astype(bool, copy=False)
            fill_val: Any = 0 if is_int_type else float("nan")
            raw = data.fill_null(fill_val).to_numpy(zero_copy_only=False)
        else:
            raw = data.to_numpy(zero_copy_only=False)
        dtype_name = str(raw.dtype)
    else:
        raw = np.asarray(data)
        if raw.size == 0:
            raise ValueError("Empty depth payload")
        is_int_type = bool(np.issubdtype(raw.dtype, np.integer))
        is_float_type = bool(np.issubdtype(raw.dtype, np.floating))
        if not (is_int_type or is_float_type):
            raise ValueError(f"Unsupported depth dtype: {raw.dtype}")
        width = _resolve_dimension(meta, "width", fallback_width, kind="depth")
        height = _resolve_dimension(meta, "height", fallback_height, kind="depth")
        expected_elems = width * height
        if raw.size != expected_elems:
            raise ValueError(
                f"Depth size mismatch: got {raw.size} elements, expected {expected_elems} ({width}x{height})"
            )
        dtype_name = str(raw.dtype)

    arr_2d = raw.reshape((height, width))
    raw_scale = meta.get("depth_scale", depth_scale if is_int_type else 1.0)
    if isinstance(raw_scale, bool):
        raise ValueError(f"Invalid depth_scale: {raw_scale!r}")
    try:
        scale = float(raw_scale)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid depth_scale: {raw_scale!r}") from exc
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError(f"Invalid depth_scale: {scale}")

    if is_int_type:
        depth_m = arr_2d.astype(np.float32) * np.float32(scale)
    else:
        # Orbbec / float32 depth is already in meters unless explicitly overridden via depth_scale != 1.0
        depth_m = arr_2d.astype(np.float32, copy=null_mask is not None)
        if scale != 1.0:
            depth_m = depth_m * np.float32(scale)

    if null_mask is not None:
        depth_m[null_mask.reshape((height, width))] = np.nan

    return depth_m, dtype_name


# ---------------------------------------------------------------------------
# PointCloud codec (dora-hub/dora-rerun + DORA_NAV FLIO / XYZI)
# ---------------------------------------------------------------------------


def encode_pointcloud_xyz(
    points_xyz: np.ndarray,
    *,
    colors_rgb: np.ndarray | None = None,
    output_format: str = "dora_xyz",
    seq: int = 0,
    stamp_ns: int = 0,
) -> pa.Array:
    """Encode Nx3 float32 points (meters) into Arrow array."""
    pts = np.ascontiguousarray(points_xyz, dtype=np.float32)
    if pts.size == 0:
        pts = pts.reshape((0, 3))
    elif pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected Nx3 point cloud, got shape {pts.shape}")

    fmt = output_format.lower()
    if fmt == "dora_xyz":
        return pa.array(pts.ravel(), type=pa.float32())

    if fmt == "dora_xyzrgb":
        if colors_rgb is None:
            cols = np.full((pts.shape[0], 3), 128, dtype=np.uint8)
        else:
            cols = np.ascontiguousarray(colors_rgb, dtype=np.uint8)
            if cols.shape != (pts.shape[0], 3):
                raise ValueError(f"Colors shape {cols.shape} does not match points {pts.shape}")
        pts_vals = pa.array(pts.ravel(), type=pa.float32())
        cols_vals = pa.array(cols.ravel(), type=pa.uint8())
        offsets = pa.array([0, len(pts_vals)], type=pa.int32())
        pts_list = pa.ListArray.from_arrays(offsets, pts_vals)
        cols_list = pa.ListArray.from_arrays(offsets, cols_vals)
        return pa.StructArray.from_arrays([pts_list, cols_list], names=["points", "colors"])

    if fmt == "dora_nav_xyzi":
        n_pts = pts.shape[0]
        out = np.empty(DORA_NAV_XYZI_HEADER_SIZE + n_pts * 16, dtype=np.uint8)
        struct.pack_into(
            DORA_NAV_XYZI_HEADER_FMT, out, 0, int(seq) & 0xFFFFFFFF, 0, float(stamp_ns) / 1e9
        )
        if n_pts > 0:
            xyzi = out[DORA_NAV_XYZI_HEADER_SIZE:].view("<f4").reshape((n_pts, 4))
            xyzi[:, :3] = pts
            xyzi[:, 3] = 0.0
        return pa.array(out, type=pa.uint8())

    raise ValueError(f"Unsupported pointcloud output_format: {output_format}")


def decode_pointcloud_xyz(
    data: pa.Array | np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> tuple[np.ndarray, str, int | None]:
    """Decode point cloud from dora-hub flat float32, StructArray, DORA_NAV FLIO, or DORA_NAV XYZI.

    Returns (points_xyz_f32_Nx3, detected_format, embedded_stamp_ns_or_None).
    """
    meta = metadata or {}

    # 1. Arrow StructArray (e.g., PR #113 large_binary XYZI/XYZ, dora_xyzrgb, or columnar x/y/z)
    if isinstance(data, pa.StructArray):
        names = [data.type[i].name for i in range(data.type.num_fields)]
        if "points" in names:
            if len(data) == 0:
                return np.empty((0, 3), dtype=np.float32), "dora_xyzrgb", None
            pts_field = data.field("points")
            if pa.types.is_binary(pts_field.type) or pa.types.is_large_binary(pts_field.type):
                width_hint = 0
                height_hint = 1
                if "width" in names:
                    w_raw = data.field("width")[0].as_py()
                    if w_raw is None:
                        raise ValueError("Invalid binary struct 'width': None")
                    try:
                        width_hint = parse_nonneg_int(w_raw, name="binary struct 'width'")
                    except ValueError as exc:
                        raise ValueError(f"Invalid binary struct 'width': {w_raw!r}") from exc
                if "height" in names:
                    h_raw = data.field("height")[0].as_py()
                    if h_raw is None:
                        raise ValueError("Invalid binary struct 'height': None")
                    try:
                        height_hint = parse_nonneg_int(h_raw, name="binary struct 'height'")
                    except ValueError as exc:
                        raise ValueError(f"Invalid binary struct 'height': {h_raw!r}") from exc
                expected_pts = width_hint * height_hint if "width" in names else 0
                scalar_buf = pts_field[0].as_buffer()
                if scalar_buf is None:
                    raise ValueError("Binary struct 'points' payload is null")
                if len(scalar_buf) == 0:
                    if expected_pts > 0:
                        raise ValueError(
                            f"Binary struct declares {expected_pts} points ({width_hint}x{height_hint}) "
                            "but 'points' payload is empty"
                        )
                    return np.empty((0, 3), dtype=np.float32), "arrow_struct_binary", None
                mv = memoryview(scalar_buf)
                if len(mv) % 4 != 0:
                    raise ValueError(
                        f"Binary struct 'points' byte length {len(mv)} is not divisible by 4"
                    )
                f32 = np.frombuffer(mv, dtype="<f4")
                fields_hint = str(meta.get("point_fields", "")).lower()
                if "width" in names and expected_pts == 0 and f32.size > 0:
                    raise ValueError(
                        f"Binary struct declares 0 points ({width_hint}x{height_hint}) "
                        f"but carries {f32.size} floats"
                    )
                if fields_hint == "xyzi":
                    stride = 4
                elif fields_hint == "xyz":
                    stride = 3
                elif expected_pts > 0 and f32.size == expected_pts * 4:
                    stride = 4
                elif expected_pts > 0 and f32.size == expected_pts * 3:
                    stride = 3
                elif f32.size % 4 == 0:
                    stride = 4
                elif f32.size % 3 == 0:
                    stride = 3
                else:
                    raise ValueError(
                        f"Binary struct 'points' float count {f32.size} does not match XYZ or XYZI"
                    )
                if f32.size % stride != 0:
                    raise ValueError(
                        f"Binary struct 'points' float count {f32.size} not divisible by stride {stride}"
                    )
                if expected_pts > 0 and f32.size // stride != expected_pts:
                    raise ValueError(
                        f"Binary struct 'points' count {f32.size // stride} disagrees with "
                        f"width*height={expected_pts}"
                    )
                pts = f32.reshape((-1, stride))[:, :3].astype(np.float32, copy=False)
                return pts, f"arrow_struct_binary_{stride}", None
            if isinstance(pts_field, (pa.ListArray, pa.LargeListArray)):
                if not pts_field[0].is_valid:
                    raise ValueError("Struct 'points' list row is null")
                offsets = pts_field.offsets
                start = int(offsets[0].as_py())
                end = int(offsets[1].as_py())
                vals = pts_field.values.slice(start, end - start)
                if vals.null_count > 0:
                    vals = vals.cast(pa.float32()).fill_null(float("nan"))
                arr = vals.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            else:
                row0 = pts_field[0].as_py()
                if row0 is None:
                    raise ValueError("Struct 'points' payload is null")
                arr = np.asarray(row0, dtype=np.float32)
            if arr.size % 3 != 0:
                raise ValueError(f"Struct 'points' length {arr.size} is not divisible by 3")
            return arr.reshape((-1, 3)), "dora_xyzrgb", None
        if {"x", "y", "z"}.issubset(names):

            def _col_f32(col: pa.Array) -> np.ndarray:
                if col.null_count > 0:
                    col = col.cast(pa.float32()).fill_null(float("nan"))
                return col.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

            x = _col_f32(data.field("x"))
            y = _col_f32(data.field("y"))
            z = _col_f32(data.field("z"))
            pts = np.stack([x, y, z], axis=-1)
            if data.null_count > 0:
                row_null = data.is_null().to_numpy(zero_copy_only=False).astype(bool, copy=False)
                pts = pts.copy()
                pts[row_null] = np.nan
            return pts, "arrow_struct_xyz", None
        raise ValueError(f"Unsupported StructArray pointcloud fields: {names}")

    if isinstance(data, pa.Array):
        pa_type = data.type
        if len(data) == 0:
            return np.empty((0, 3), dtype=np.float32), "empty", None
        if pa.types.is_uint8(pa_type):
            if data.null_count > 0:
                raise ValueError(f"Binary uint8 pointcloud contains {data.null_count} null bytes")
            raw = data.to_numpy(zero_copy_only=False)
            is_uint8_binary = True
            is_float_flat = False
        elif pa.types.is_floating(pa_type):
            raw = (
                data.fill_null(float("nan")).to_numpy(zero_copy_only=False)
                if data.null_count > 0
                else data.to_numpy(zero_copy_only=False)
            )
            is_uint8_binary = False
            is_float_flat = True
        else:
            raise ValueError(f"Unsupported Arrow pointcloud dtype: {pa_type}")
    else:
        raw = np.asarray(data)
        if raw.size == 0:
            return np.empty((0, 3), dtype=np.float32), "empty", None
        is_uint8_binary = raw.dtype == np.uint8
        is_float_flat = bool(np.issubdtype(raw.dtype, np.floating))

    # 2. DORA_NAV binary uint8 payload (FLIO v1 or legacy XYZI) — zero full-buffer bytes copy
    if is_uint8_binary:
        raw_u8 = np.ascontiguousarray(raw, dtype=np.uint8)
        mv = memoryview(raw_u8)
        nbytes = len(mv)
        if nbytes >= FLIO_HEADER_SIZE and mv[:4] == b"FLIO":
            (
                _magic,
                version,
                _endian,
                _kind,
                _flags,
                hdr_size,
                stride,
                _seq,
                ts_sec,
                pt_count,
                payload_bytes,
                _dims,
            ) = struct.unpack_from(FLIO_HEADER_FMT, mv, 0)
            if version != 1 or hdr_size != FLIO_HEADER_SIZE or stride != 24:
                raise ValueError(
                    f"Unsupported FLIO header: version={version}, hdr={hdr_size}, stride={stride}"
                )
            if not math.isfinite(ts_sec):
                raise ValueError(f"Non-finite FLIO timestamp: {ts_sec}")
            if ts_sec < 0.0:
                raise ValueError(f"Negative FLIO timestamp: {ts_sec}")
            if payload_bytes not in (0, pt_count * stride):
                raise ValueError(
                    f"FLIO header payload_bytes={payload_bytes} disagrees with pt_count*stride={pt_count * stride}"
                )
            end_off = hdr_size + pt_count * stride
            if end_off > nbytes:
                raise ValueError(
                    f"Truncated FLIO payload: expected {pt_count * stride}B, got {nbytes - hdr_size}B"
                )
            if pt_count == 0:
                return np.empty((0, 3), dtype=np.float32), "dora_nav_flio", round(ts_sec * 1e9)
            # Zero-copy strided float32 view of x, y, z (24B stride) directly over Arrow buffer
            pts_f32 = np.frombuffer(mv[hdr_size:end_off], dtype="<f4").reshape((pt_count, 6))[:, :3]
            return pts_f32.astype(np.float32, copy=False), "dora_nav_flio", round(ts_sec * 1e9)

        if nbytes >= DORA_NAV_XYZI_HEADER_SIZE and (nbytes - DORA_NAV_XYZI_HEADER_SIZE) % 16 == 0:
            _seq, _reserved, ts_sec = struct.unpack_from(DORA_NAV_XYZI_HEADER_FMT, mv, 0)
            if not math.isfinite(ts_sec):
                raise ValueError(f"Non-finite DORA_NAV XYZI timestamp: {ts_sec}")
            if ts_sec < 0.0:
                raise ValueError(f"Negative DORA_NAV XYZI timestamp: {ts_sec}")
            if nbytes == DORA_NAV_XYZI_HEADER_SIZE:
                return np.empty((0, 3), dtype=np.float32), "dora_nav_xyzi", round(ts_sec * 1e9)
            # Zero-copy strided view over xyzi (16B stride)
            xyzi = np.frombuffer(mv[DORA_NAV_XYZI_HEADER_SIZE:], dtype="<f4").reshape((-1, 4))
            return xyzi[:, :3].astype(np.float32, copy=False), "dora_nav_xyzi", round(ts_sec * 1e9)

        raise ValueError(f"Unrecognized uint8 binary pointcloud of length {nbytes}")

    # 3. Flat float32 / float64 array (dora-rerun points3d or xyzi)
    if is_float_flat:
        raw_hint = meta.get("point_fields")
        has_explicit_hint = raw_hint is not None and str(raw_hint).strip() != ""
        fields_hint = str(raw_hint).strip().lower() if has_explicit_hint else ""
        if has_explicit_hint:
            if fields_hint == "xyz":
                stride = 3
            elif fields_hint == "xyzi":
                stride = 4
            else:
                raise ValueError(
                    f"Unsupported flat float point_fields '{fields_hint}'; expected 'xyz' or 'xyzi'"
                )
            if raw.size % stride != 0:
                raise ValueError(
                    f"Flat float pointcloud length {raw.size} not divisible by declared "
                    f"point_fields='{fields_hint}' (stride {stride})"
                )
        else:
            if raw.size % 3 == 0:
                stride = 3
            elif raw.size % 4 == 0:
                stride = 4
            else:
                raise ValueError(
                    f"Flat float pointcloud length {raw.size} not divisible by stride 3 or 4"
                )
        pts = raw.astype(np.float32, copy=False).reshape((-1, stride))[:, :3]
        return pts, f"dora_flat_{stride}", None

    raise ValueError(f"Unsupported pointcloud array dtype: {raw.dtype}")


# ---------------------------------------------------------------------------
# BBox2D codec (dora-yolo StructArray + dora-object-to-pose flat + JSON)
# ---------------------------------------------------------------------------


def encode_bboxes2d(
    bboxes: np.ndarray | list[list[float]],
    confs: np.ndarray | list[float],
    labels: list[str],
) -> pa.Array:
    """Encode 2D detections into exact dora-yolo Arrow StructArray format."""
    arr_b = np.asarray(bboxes, dtype=np.float32).ravel()
    arr_c = np.asarray(confs, dtype=np.float32).ravel()
    lbls = [str(lb) for lb in labels]
    return pa.array(
        [{"bbox": arr_b.tolist(), "conf": arr_c.tolist(), "labels": lbls}],
        type=BBOX2D_BATCH_TYPE,
    )


def _xywh_to_xyxy(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    # Ultralytics results.boxes.xywh uses center-x, center-y, width, height
    return (x - w * 0.5, y - h * 0.5, x + w * 0.5, y + h * 0.5)


def decode_bboxes2d(
    data: pa.Array | np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> list[BBox2D]:
    """Decode 2D detections from dora-yolo StructArray, flat int64/float32 array, or JSON."""
    meta = metadata or {}
    bbox_fmt = str(meta.get("format", "xyxy")).strip().lower()
    if bbox_fmt not in ("xyxy", "xywh"):
        raise ValueError(f"Unsupported bbox format '{bbox_fmt}'; expected 'xyxy' or 'xywh'")

    if isinstance(data, pa.StructArray):
        if len(data) == 0:
            return []
        row = data[0].as_py()
        if not isinstance(row, dict):
            raise ValueError("Null or malformed bbox StructArray row")
        flat_bbox = row.get("bbox")
        if flat_bbox is None:
            flat_bbox = []
        if not isinstance(flat_bbox, (list, tuple)):
            raise ValueError(f"Invalid bbox field type: {type(flat_bbox).__name__}")
        confs = row.get("conf")
        if confs is None:
            confs = []
        labels = row.get("labels")
        if labels is None:
            labels = []
        if len(flat_bbox) % 4 != 0:
            raise ValueError(f"bbox list length {len(flat_bbox)} is not divisible by 4")
        n = len(flat_bbox) // 4
        out: list[BBox2D] = []
        for i in range(n):
            raw_coords = flat_bbox[4 * i : 4 * i + 4]
            if any(isinstance(v, bool) or v is None for v in raw_coords):
                raise ValueError(f"Invalid null or boolean bbox coordinate in {raw_coords!r}")
            a, b, c, d = (
                float(raw_coords[0]),
                float(raw_coords[1]),
                float(raw_coords[2]),
                float(raw_coords[3]),
            )
            x1, y1, x2, y2 = _xywh_to_xyxy(a, b, c, d) if bbox_fmt == "xywh" else (a, b, c, d)
            if i < len(confs):
                conf = parse_finite_float(confs[i], name="bbox confidence")
            else:
                conf = 1.0
            label = str(labels[i]) if i < len(labels) and labels[i] is not None else "unknown"
            out.append(BBox2D(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, label=label))
        return out

    # JSON string or UTF-8 uint8 bytes fallback
    if isinstance(data, pa.Array) and (
        pa.types.is_string(data.type) or pa.types.is_large_string(data.type)
    ):
        if len(data) == 0:
            return []
        raw_str = data[0].as_py()
        if not isinstance(raw_str, str):
            raise ValueError("Null JSON bbox string payload")
        parsed = json.loads(raw_str)
        return _parse_json_bboxes(parsed, bbox_fmt)

    if isinstance(data, pa.Array):
        if len(data) == 0:
            return []
        if pa.types.is_uint8(data.type):
            if data.null_count > 0:
                raise ValueError(f"JSON uint8 bbox payload contains {data.null_count} null bytes")
            raw = data.to_numpy(zero_copy_only=False)
            parsed = json.loads(raw.tobytes().decode("utf-8"))
            return _parse_json_bboxes(parsed, bbox_fmt)
        if not (pa.types.is_integer(data.type) or pa.types.is_floating(data.type)):
            raise ValueError(f"Unsupported Arrow bbox dtype: {data.type}")
        raw = (
            data.cast(pa.float32()).fill_null(float("nan")).to_numpy(zero_copy_only=False)
            if data.null_count > 0
            else data.to_numpy(zero_copy_only=False)
        )
    else:
        raw = np.asarray(data)
        if raw.size == 0:
            return []
        if raw.dtype == np.uint8:
            parsed = json.loads(raw.tobytes().decode("utf-8"))
            return _parse_json_bboxes(parsed, bbox_fmt)

    # Flat Int64 / Float32 array (dora-object-to-pose style)
    if raw.size % 4 != 0:
        raise ValueError(f"Flat bbox array length {raw.size} not divisible by 4")
    coords = raw.astype(np.float32).reshape((-1, 4))
    out_flat: list[BBox2D] = []
    for row in coords:
        a, b, c, d = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        x1, y1, x2, y2 = _xywh_to_xyxy(a, b, c, d) if bbox_fmt == "xywh" else (a, b, c, d)
        out_flat.append(BBox2D(x1=x1, y1=y1, x2=x2, y2=y2, confidence=1.0, label="unknown"))
    return out_flat


def _parse_json_bboxes(parsed: Any, bbox_fmt: str) -> list[BBox2D]:
    items = parsed.get("detections", parsed) if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        raise ValueError(f"Expected list of JSON detections, got {type(items).__name__}")
    out: list[BBox2D] = []
    for item in items:
        if not isinstance(item, dict) or "bbox" not in item:
            raise ValueError(f"Invalid JSON bbox entry: {item!r}")
        coords = item["bbox"]
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            raise ValueError(f"JSON bbox must have exactly 4 coordinates, got {coords!r}")
        if any(isinstance(v, bool) or v is None for v in coords):
            raise ValueError(f"Invalid null or boolean JSON bbox coordinate: {coords!r}")
        a, b, c, d = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
        x1, y1, x2, y2 = _xywh_to_xyxy(a, b, c, d) if bbox_fmt == "xywh" else (a, b, c, d)
        raw_conf = item.get("conf", item.get("confidence", 1.0))
        conf = parse_finite_float(raw_conf, name="bbox confidence")
        out.append(
            BBox2D(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=conf,
                label=str(item.get("label", item.get("class", "unknown"))),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Detections3D codec
# ---------------------------------------------------------------------------


def encode_detections3d(detections: list[Detection3D]) -> pa.Array:
    """Encode list of 3D detections as a typed Arrow StructArray."""
    rows = [
        {
            "label": d.label,
            "confidence": float(d.confidence),
            "x": float(d.x),
            "y": float(d.y),
            "z": float(d.z),
            "size_x": float(d.size_x),
            "size_y": float(d.size_y),
            "size_z": float(d.size_z),
            "bbox_x1": float(d.bbox_x1),
            "bbox_y1": float(d.bbox_y1),
            "bbox_x2": float(d.bbox_x2),
            "bbox_y2": float(d.bbox_y2),
            "valid_depth_points": int(d.valid_depth_points),
            "valid_depth_ratio": float(d.valid_depth_ratio),
            "item_validity": d.item_validity,
            "item_reason": d.item_reason,
        }
        for d in detections
    ]
    return pa.array(rows, type=DETECTION3D_TYPE)


def decode_detections3d(data: pa.Array) -> list[Detection3D]:
    """Decode typed Arrow StructArray into Detection3D list."""
    return [Detection3D(**item) for item in data.to_pylist()]


def encode_rerun_boxes3d(detections: list[Detection3D]) -> pa.Array:
    """Encode finite 3D detections into dora-rerun boxes3d format (center_size)."""
    flat_bbox: list[float] = []
    labels: list[str] = []
    for d in detections:
        if np.isfinite(d.x) and np.isfinite(d.y) and np.isfinite(d.z):
            sx = d.size_x if np.isfinite(d.size_x) and d.size_x > 0 else 0.1
            sy = d.size_y if np.isfinite(d.size_y) and d.size_y > 0 else 0.1
            sz = d.size_z if np.isfinite(d.size_z) and d.size_z > 0 else 0.1
            flat_bbox.extend([float(d.x), float(d.y), float(d.z), float(sx), float(sy), float(sz)])
            labels.append(f"{d.label} ({d.confidence:.2f})")
    return pa.array([{"bbox": flat_bbox, "labels": labels}], type=RERUN_BOXES3D_TYPE)


# ---------------------------------------------------------------------------
# LaserScan codec
# ---------------------------------------------------------------------------


def encode_laserscan(
    scan: LaserScan,
    *,
    output_encoding: str = "arrow",
    frame_id: str = "laser_frame",
    stamp_ns: int = 0,
    seq: int = 0,
) -> pa.Array:
    """Encode LaserScan into typed Arrow StructArray (default) or DORA_NAV-style JSON uint8 bytes."""
    ranges_f32 = np.asarray(scan.ranges, dtype=np.float32).ravel()
    intensities_f32 = np.asarray(scan.intensities, dtype=np.float32).ravel()

    enc = output_encoding.lower()
    if enc == "arrow":
        ranges_arr = pa.array(np.ascontiguousarray(ranges_f32, dtype=np.float32), type=pa.float32())
        intens_arr = pa.array(
            np.ascontiguousarray(intensities_f32, dtype=np.float32), type=pa.float32()
        )
        ranges_list = pa.ListArray.from_arrays(
            pa.array([0, len(ranges_arr)], type=pa.int32()), ranges_arr
        )
        intens_list = pa.ListArray.from_arrays(
            pa.array([0, len(intens_arr)], type=pa.int32()), intens_arr
        )
        return pa.StructArray.from_arrays(
            [
                pa.array([float(scan.angle_min)], type=pa.float32()),
                pa.array([float(scan.angle_max)], type=pa.float32()),
                pa.array([float(scan.angle_increment)], type=pa.float32()),
                pa.array([float(scan.time_increment)], type=pa.float32()),
                pa.array([float(scan.scan_time)], type=pa.float32()),
                pa.array([float(scan.range_min)], type=pa.float32()),
                pa.array([float(scan.range_max)], type=pa.float32()),
                ranges_list,
                intens_list,
            ],
            fields=list(LASERSCAN_TYPE),
        )

    if enc == "json":
        sec = int(stamp_ns // 1_000_000_000)
        nanosec = int(stamp_ns % 1_000_000_000)
        # RFC 8259 JSON doesn't allow Infinity/NaN; map non-finite values to null
        ranges_json = [None if not np.isfinite(v) else float(v) for v in ranges_f32]
        intens_json = [None if not np.isfinite(v) else float(v) for v in intensities_f32]
        obj = {
            "header": {
                "stamp": {"sec": sec, "nanosec": nanosec},
                "frame_id": frame_id,
                "seq": int(seq),
            },
            "angle_min": float(scan.angle_min),
            "angle_max": float(scan.angle_max),
            "angle_increment": float(scan.angle_increment),
            "time_increment": float(scan.time_increment),
            "scan_time": float(scan.scan_time),
            "range_min": float(scan.range_min),
            "range_max": float(scan.range_max),
            "ranges": ranges_json,
            "intensities": intens_json,
        }
        payload = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return pa.array(np.frombuffer(payload, dtype=np.uint8), type=pa.uint8())

    raise ValueError(f"Unsupported LaserScan output_encoding: {output_encoding}")


def decode_laserscan(data: pa.Array, metadata: dict[str, Any] | None = None) -> LaserScan:
    """Decode LaserScan from Arrow StructArray or JSON uint8 bytes."""
    if isinstance(data, pa.StructArray):
        if len(data) == 0:
            raise ValueError("Empty LaserScan StructArray")
        r_field = data.field("ranges")
        i_field = data.field("intensities")
        if isinstance(r_field, (pa.ListArray, pa.LargeListArray)):
            r_off = r_field.offsets
            r_s, r_e = int(r_off[0].as_py()), int(r_off[1].as_py())
            ranges = (
                r_field.values.slice(r_s, r_e - r_s)
                .to_numpy(zero_copy_only=False)
                .astype(np.float32, copy=False)
            )
        else:
            ranges = np.asarray(r_field[0].as_py() or [], dtype=np.float32)
        if isinstance(i_field, (pa.ListArray, pa.LargeListArray)):
            i_off = i_field.offsets
            i_s, i_e = int(i_off[0].as_py()), int(i_off[1].as_py())
            intensities = (
                i_field.values.slice(i_s, i_e - i_s)
                .to_numpy(zero_copy_only=False)
                .astype(np.float32, copy=False)
            )
        else:
            intensities = np.asarray(i_field[0].as_py() or [], dtype=np.float32)
        return LaserScan(
            angle_min=float(data.field("angle_min")[0].as_py()),
            angle_max=float(data.field("angle_max")[0].as_py()),
            angle_increment=float(data.field("angle_increment")[0].as_py()),
            time_increment=float(data.field("time_increment")[0].as_py()),
            scan_time=float(data.field("scan_time")[0].as_py()),
            range_min=float(data.field("range_min")[0].as_py()),
            range_max=float(data.field("range_max")[0].as_py()),
            ranges=ranges,
            intensities=intensities,
        )
    raw = data.to_numpy(zero_copy_only=False)
    obj = json.loads(raw.tobytes().decode("utf-8"))
    ranges = np.asarray(
        [np.inf if v is None else float(v) for v in obj["ranges"]], dtype=np.float32
    )
    intensities = np.asarray(obj.get("intensities", []), dtype=np.float32)
    return LaserScan(
        angle_min=float(obj["angle_min"]),
        angle_max=float(obj["angle_max"]),
        angle_increment=float(obj["angle_increment"]),
        time_increment=float(obj.get("time_increment", 0.0)),
        scan_time=float(obj.get("scan_time", 0.0)),
        range_min=float(obj["range_min"]),
        range_max=float(obj["range_max"]),
        ranges=ranges,
        intensities=intensities,
    )


# ---------------------------------------------------------------------------
# Keypoints codec (N9 O-39 YOLO26-pose 17-point & Motion Capture 3D)
# ---------------------------------------------------------------------------


def encode_keypoints_batch(frames: list[KeypointsFrame]) -> pa.Array:
    """Encode 0..P human keypoint skeletons into a typed multi-row Arrow StructArray."""
    rows = []
    for frame in frames:
        coords = np.asarray(frame.coords, dtype=np.float32)
        confs = np.asarray(frame.confidences, dtype=np.float32).ravel()
        names = list(frame.names) if frame.names else list(COCO17_KEYPOINT_NAMES[: confs.size])
        rows.append(
            {
                "source_type": str(frame.source_type),
                "person_id": int(frame.person_id),
                "dims": int(frame.dims),
                "coords": coords.ravel().tolist(),
                "confidences": confs.tolist(),
                "names": [str(n) for n in names],
            }
        )
    return pa.array(rows, type=KEYPOINTS_TYPE)


def encode_keypoints(frame: KeypointsFrame) -> pa.Array:
    """Encode a single human keypoints frame (O-39 2D 17-point or mocap 3D) into Arrow StructArray."""
    return encode_keypoints_batch([frame])


def decode_keypoints_batch(
    data: pa.Array | np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> list[KeypointsFrame]:
    """Decode 1..P human skeletons from multi-row Arrow StructArray, JSON, or flat float32."""
    meta = metadata or {}
    stamp_ns = int(meta.get("stamp_ns", 0))

    if isinstance(data, pa.StructArray):
        if len(data) == 0:
            return []
        frames: list[KeypointsFrame] = []
        for row in data.to_pylist():
            dims = int(row.get("dims", 2))
            coords_flat = np.asarray(row.get("coords") or [], dtype=np.float32)
            coords = (
                coords_flat.reshape((-1, dims))
                if coords_flat.size > 0
                else np.empty((0, dims), dtype=np.float32)
            )
            confs = np.asarray(row.get("confidences") or [], dtype=np.float32)
            names = [str(n) for n in (row.get("names") or COCO17_KEYPOINT_NAMES[: coords.shape[0]])]
            frames.append(
                KeypointsFrame(
                    source_type=str(row.get("source_type", "yolo_pose_2d")),
                    person_id=int(row.get("person_id", len(frames))),
                    dims=dims,
                    coords=coords,
                    confidences=confs,
                    names=names,
                    stamp_ns=stamp_ns,
                )
            )
        return frames

    single = decode_keypoints(data, metadata)
    return [single] if single.coords.shape[0] > 0 else []


def decode_keypoints(
    data: pa.Array | np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> KeypointsFrame:
    """Decode human keypoints from Arrow StructArray, JSON bytes/string, or flat float32 (17x3)."""
    meta = metadata or {}
    stamp_ns = int(meta.get("stamp_ns", 0))

    if isinstance(data, pa.StructArray):
        if len(data) == 0:
            return KeypointsFrame(
                "yolo_pose_2d",
                -1,
                2,
                np.empty((0, 2), dtype=np.float32),
                np.empty(0, dtype=np.float32),
                [],
                stamp_ns,
            )
        row = data[0].as_py()
        dims = int(row.get("dims", 2))
        coords_flat = np.asarray(row.get("coords") or [], dtype=np.float32)
        coords = (
            coords_flat.reshape((-1, dims))
            if coords_flat.size > 0
            else np.empty((0, dims), dtype=np.float32)
        )
        confs = np.asarray(row.get("confidences") or [], dtype=np.float32)
        names = [str(n) for n in (row.get("names") or COCO17_KEYPOINT_NAMES[: coords.shape[0]])]
        return KeypointsFrame(
            source_type=str(row.get("source_type", "yolo_pose_2d")),
            person_id=int(row.get("person_id", 0)),
            dims=dims,
            coords=coords,
            confidences=confs,
            names=names,
            stamp_ns=stamp_ns,
        )

    if isinstance(data, pa.Array) and (
        pa.types.is_string(data.type) or pa.types.is_large_string(data.type)
    ):
        obj = json.loads(data[0].as_py())
        return _parse_json_keypoints(obj, stamp_ns)

    raw = data.to_numpy(zero_copy_only=False) if isinstance(data, pa.Array) else np.asarray(data)
    if raw.size == 0:
        return KeypointsFrame(
            "yolo_pose_2d",
            -1,
            2,
            np.empty((0, 2), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            [],
            stamp_ns,
        )
    if raw.dtype == np.uint8:
        obj = json.loads(raw.tobytes().decode("utf-8"))
        return _parse_json_keypoints(obj, stamp_ns)

    # Flat float32 fallback: [x, y, conf] * K (YOLO26-pose) or [x, y, z, conf] * K (mocap)
    src_type = str(meta.get("source_type", "yolo_pose_2d"))
    dims = 3 if src_type == "mocap_3d" or int(meta.get("dims", 2)) == 3 else 2
    stride = dims + 1
    if raw.size % stride != 0:
        raise ValueError(f"Flat keypoints length {raw.size} is not divisible by stride {stride}")
    mat = raw.astype(np.float32).reshape((-1, stride))
    return KeypointsFrame(
        source_type=src_type,
        person_id=int(meta.get("person_id", 0)),
        dims=dims,
        coords=np.ascontiguousarray(mat[:, :dims]),
        confidences=np.ascontiguousarray(mat[:, dims]),
        names=list(COCO17_KEYPOINT_NAMES[: mat.shape[0]]),
        stamp_ns=stamp_ns,
    )


def _parse_json_keypoints(obj: dict[str, Any], stamp_ns: int) -> KeypointsFrame:
    dims = int(obj.get("dims", 3 if obj.get("source_type") == "mocap_3d" else 2))
    coords = np.asarray(obj.get("coords", []), dtype=np.float32)
    if coords.size == 0:
        coords = np.empty((0, dims), dtype=np.float32)
    else:
        coords = coords.reshape((-1, dims))
    confs = np.asarray(obj.get("confidences", [1.0] * coords.shape[0]), dtype=np.float32)
    names = [str(n) for n in obj.get("names", COCO17_KEYPOINT_NAMES[: coords.shape[0]])]
    return KeypointsFrame(
        source_type=str(obj.get("source_type", "mocap_3d" if dims == 3 else "yolo_pose_2d")),
        person_id=int(obj.get("person_id", 0)),
        dims=dims,
        coords=coords,
        confidences=confs,
        names=names,
        stamp_ns=stamp_ns,
    )


# ---------------------------------------------------------------------------
# IntentResult codec (N9 O-38 output -> control/planning gateway)
# ---------------------------------------------------------------------------


def encode_intent_result(result: IntentResult) -> pa.Array:
    """Encode O-38 intent recognition result into typed Arrow StructArray."""
    return pa.array(
        [
            {
                "intent": str(result.intent),
                "confidence": float(result.confidence),
                "suggested_action": str(result.suggested_action),
                "recognizer": str(result.recognizer),
                "recognizer_version": str(result.recognizer_version),
                "source_type": str(result.source_type),
                "visible_keypoints": int(result.visible_keypoints),
                "mean_keypoint_conf": float(result.mean_keypoint_conf),
                "explanation": str(result.explanation),
            }
        ],
        type=INTENT_RESULT_TYPE,
    )


def decode_intent_result(data: pa.Array) -> IntentResult:
    """Decode O-38 intent recognition result from Arrow StructArray."""
    row = data[0].as_py()
    return IntentResult(
        intent=str(row["intent"]),
        confidence=float(row["confidence"]),
        suggested_action=str(row["suggested_action"]),
        recognizer=str(row["recognizer"]),
        recognizer_version=str(row["recognizer_version"]),
        source_type=str(row["source_type"]),
        visible_keypoints=int(row["visible_keypoints"]),
        mean_keypoint_conf=float(row["mean_keypoint_conf"]),
        explanation=str(row.get("explanation", "")),
    )


# ---------------------------------------------------------------------------
# Instance Masks codec (N7 O-12 SAM 2 -> O-13 optional mask lifting)
# ---------------------------------------------------------------------------


def decode_masks(
    data: pa.Array | np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Decode flattened boolean or float32 (>0) instance masks into (M, H, W) bool array."""
    if isinstance(data, pa.Array):
        if len(data) == 0:
            return np.empty((0, height, width), dtype=bool)
        if pa.types.is_boolean(data.type):
            arr = data.fill_null(False) if data.null_count > 0 else data
            raw = arr.to_numpy(zero_copy_only=False)
        elif pa.types.is_integer(data.type) or pa.types.is_floating(data.type):
            arr = data.fill_null(0) if data.null_count > 0 else data
            raw = arr.to_numpy(zero_copy_only=False)
        else:
            raise ValueError(f"Unsupported Arrow mask dtype: {data.type}")
    else:
        raw = np.asarray(data)
        if raw.size == 0:
            return np.empty((0, height, width), dtype=bool)
    plane = height * width
    if plane <= 0 or raw.size % plane != 0:
        raise ValueError(f"Masks length {raw.size} not divisible by H*W={plane}")
    m = raw.size // plane
    if raw.dtype == np.bool_:
        return raw.reshape((m, height, width))
    return (raw.astype(np.float32) > 0.0).reshape((m, height, width))
