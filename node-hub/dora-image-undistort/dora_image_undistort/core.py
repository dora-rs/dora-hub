"""Pure algorithmic core for O-03 Image Undistortion (pinhole & fisheye)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from dora_image_undistort._common.config import normalize_camera_intrinsics_config
from dora_image_undistort._common.schema import parse_positive_int

INTERP_MAP: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos4": cv2.INTER_LANCZOS4,
}

OUTPUT_ENCODINGS: tuple[str, ...] = ("auto", "bgr8", "rgb8")


def convert_image_encoding(
    image: np.ndarray,
    src_encoding: str,
    target_encoding: str,
) -> tuple[np.ndarray, str]:
    """Convert 3-channel uint8 image between bgr8 and rgb8 when configured."""
    tgt = target_encoding.lower()
    src = src_encoding.lower()
    if tgt == "auto" or tgt == src or image.ndim != 3 or image.shape[2] != 3:
        return image, src_encoding
    if src == "bgr8" and tgt == "rgb8":
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "rgb8"
    if src == "rgb8" and tgt == "bgr8":
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR), "bgr8"
    return image, src_encoding


@dataclass
class UndistortConfig:
    camera_model: str
    width: int
    height: int
    camera_matrix: np.ndarray  # (3, 3) float64
    distortion_coeffs: np.ndarray  # (N,) float64
    use_optimal_new_camera_matrix: bool = False
    alpha: float = 0.0
    interpolation: str = "linear"
    frame_id: str = "camera_color_optical_frame"
    source: str = "o03_image_undistort"
    operator_version: str = "0.1.0"
    default_input_encoding: str = "bgr8"
    output_encoding: str = "auto"

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> UndistortConfig:
        cfg = normalize_camera_intrinsics_config(cfg)
        model = str(cfg.get("camera_model", "pinhole")).lower()
        if model not in ("pinhole", "fisheye"):
            raise ValueError(f"Unsupported camera_model '{model}'; expected 'pinhole' or 'fisheye'")

        try:
            width = parse_positive_int(cfg["width"], name="width")
            height = parse_positive_int(cfg["height"], name="height")
        except ValueError as exc:
            raise ValueError(f"Invalid image size: {exc}") from exc

        k_mat = np.asarray(cfg["camera_matrix"], dtype=np.float64)
        if k_mat.size == 9:
            k_mat = k_mat.reshape((3, 3))
        if k_mat.shape != (3, 3) or not np.all(np.isfinite(k_mat)):
            raise ValueError(f"Invalid camera_matrix: shape={k_mat.shape}")
        if k_mat[0, 0] <= 0 or k_mat[1, 1] <= 0:
            raise ValueError("Focal lengths fx and fy must be positive")

        dist = np.asarray(cfg["distortion_coeffs"], dtype=np.float64).ravel()
        if not np.all(np.isfinite(dist)):
            raise ValueError("distortion_coeffs contains NaN or Inf")
        if model == "fisheye" and dist.size != 4:
            raise ValueError(f"Fisheye model requires exactly 4 distortion coeffs, got {dist.size}")
        if model == "pinhole" and dist.size not in (4, 5, 8, 12, 14):
            raise ValueError(
                f"Pinhole model requires 4/5/8/12/14 distortion coeffs, got {dist.size}"
            )

        interp = str(cfg.get("interpolation", "linear")).lower()
        if interp not in INTERP_MAP:
            raise ValueError(
                f"Unsupported interpolation '{interp}'; expected one of {list(INTERP_MAP)}"
            )
        out_enc = str(cfg.get("output_encoding", "auto")).lower()
        if out_enc not in OUTPUT_ENCODINGS:
            raise ValueError(
                f"Unsupported output_encoding '{out_enc}'; expected one of {OUTPUT_ENCODINGS}"
            )
        raw_alpha = cfg.get("alpha", 0.0)
        if isinstance(raw_alpha, bool):
            raise ValueError(f"Invalid alpha: boolean value {raw_alpha!r} is not allowed")
        alpha = float(raw_alpha)
        if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be finite and in [0.0, 1.0], got {raw_alpha!r}")

        return cls(
            camera_model=model,
            width=width,
            height=height,
            camera_matrix=k_mat,
            distortion_coeffs=dist,
            use_optimal_new_camera_matrix=bool(cfg.get("use_optimal_new_camera_matrix", False)),
            alpha=alpha,
            interpolation=interp,
            frame_id=str(cfg.get("frame_id", "camera_color_optical_frame")),
            source=str(cfg.get("source", "o03_image_undistort")),
            operator_version=str(cfg.get("operator_version", "0.1.0")),
            default_input_encoding=str(cfg.get("default_input_encoding", "bgr8")),
            output_encoding=out_enc,
        )


class CameraUndistorter:
    """Precomputes OpenCV remap LUTs for fast per-frame distortion removal."""

    def __init__(self, config: UndistortConfig) -> None:
        self.config = config
        self._interp_flag = INTERP_MAP[config.interpolation]
        (
            self.new_camera_matrix,
            self._map1,
            self._map2,
            self._map1_nn,
            self._map2_nn,
        ) = self._build_maps()

    def _build_maps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        size = (cfg.width, cfg.height)
        eye = np.eye(3, dtype=np.float64)

        if cfg.camera_model == "pinhole":
            if cfg.use_optimal_new_camera_matrix:
                new_k, _roi = cv2.getOptimalNewCameraMatrix(
                    cfg.camera_matrix, cfg.distortion_coeffs, size, cfg.alpha, size
                )
            else:
                new_k = cfg.camera_matrix.copy()
            map1_f32, map2_f32 = cv2.initUndistortRectifyMap(
                cfg.camera_matrix, cfg.distortion_coeffs, eye, new_k, size, cv2.CV_32FC1
            )
        else:
            # Fisheye model (equidistant) -> perspective rectified projection
            if cfg.use_optimal_new_camera_matrix:
                new_k = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                    cfg.camera_matrix, cfg.distortion_coeffs, size, eye, balance=cfg.alpha
                )
            else:
                new_k = cfg.camera_matrix.copy()
            map1_f32, map2_f32 = cv2.fisheye.initUndistortRectifyMap(
                cfg.camera_matrix, cfg.distortion_coeffs, eye, new_k, size, cv2.CV_32FC1
            )

        # Build dedicated fixed-point maps: bilinear/cubic/lanczos vs nearest-neighbor.
        # On OpenCV 4.10+, passing a bilinear CV_16SC2 map to INTER_NEAREST introduces a
        # 1-pixel spatial shift; convertMaps(..., nninterpolation=True) preserves exact identity.
        map1_interp, map2_interp = cv2.convertMaps(
            map1_f32, map2_f32, cv2.CV_16SC2, nninterpolation=False
        )
        map1_nn, map2_nn = cv2.convertMaps(map1_f32, map2_f32, cv2.CV_16SC2, nninterpolation=True)
        return new_k, map1_interp, map2_interp, map1_nn, map2_nn

    def output_intrinsics_metadata(self) -> dict[str, Any]:
        """Return declared output intrinsics for the rectified perspective projection."""
        k = self.new_camera_matrix
        return {
            "camera_model": "pinhole",
            "input_camera_model": self.config.camera_model,
            "camera_matrix": [float(v) for v in k.ravel()],
            "focal": [float(k[0, 0]), float(k[1, 1])],
            "focal_length": [float(k[0, 0]), float(k[1, 1])],
            "principal_point": [float(k[0, 2]), float(k[1, 2])],
            "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        }

    def undistort(self, image: np.ndarray) -> np.ndarray:
        """Apply precomputed remap table to an input HxW or HxWxC uint8 image."""
        if image.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}")
        h, w = image.shape[:2]
        if w != self.config.width or h != self.config.height:
            raise ValueError(
                f"Resolution mismatch: input is {w}x{h}, configured calibration is "
                f"{self.config.width}x{self.config.height}"
            )
        if self._interp_flag == cv2.INTER_NEAREST:
            return cv2.remap(image, self._map1_nn, self._map2_nn, interpolation=cv2.INTER_NEAREST)
        return cv2.remap(image, self._map1, self._map2, interpolation=self._interp_flag)

    def undistort_depth(self, depth: np.ndarray) -> np.ndarray:
        """Apply dedicated nearest-neighbor remap table to a 2D depth map.

        Nearest-neighbor interpolation prevents phantom flying pixels along depth
        discontinuities, and borderValue=0 marks out-of-FOV pixels as invalid.
        """
        if depth.ndim != 2:
            raise ValueError(f"Expected 2D depth map, got shape {depth.shape}")
        h, w = depth.shape
        if w != self.config.width or h != self.config.height:
            raise ValueError(
                f"Depth resolution mismatch: input is {w}x{h}, configured calibration is "
                f"{self.config.width}x{self.config.height}"
            )
        return cv2.remap(
            depth,
            self._map1_nn,
            self._map2_nn,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
