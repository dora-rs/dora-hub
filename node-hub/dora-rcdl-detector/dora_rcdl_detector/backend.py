"""Rockchip preflight and inference through RCDL."""

import importlib
import os
from pathlib import Path

from dora_vision_common.contract import Detection, ImageFrame


def _load_rcdl():
    return importlib.import_module("rcdl")


def _compatible_board() -> bool:
    try:
        compatible = Path("/proc/device-tree/compatible").read_bytes().split(b"\0")
    except OSError:
        return False
    return any(chip in compatible for chip in (b"rockchip,rk3588", b"rockchip,rk3588s"))


def _render_device() -> Path | None:
    for node in Path("/sys/class/drm").glob("renderD*"):
        if (node / "device" / "driver").resolve().name.lower() == "rknpu":
            return Path("/dev/dri") / node.name
    return None


def _read_write(path: Path) -> bool:
    return os.access(path, os.R_OK | os.W_OK)


def check_runtime(
    model: Path, require_video: bool, dma_heap: str = "system", *, require_rga: bool = False,
) -> None:
    """Check the board, model, RCDL and device access before inference starts.

    Args:
        model: The RKNN model file.
        require_video: Also check MPP, RGA and the DMA heap for H.264 input.
        dma_heap: The DMA heap the video decoder allocates from.
        require_rga: Also check RGA, for `PREPROCESSOR=rga`.

    Raises:
        RuntimeError: Naming the first missing requirement.

    """
    if not _compatible_board():
        raise RuntimeError("dora-rcdl-detector requires a Rockchip RK3588 or RK3588S board")
    if not model.is_file() or not os.access(model, os.R_OK):
        raise RuntimeError(f"cannot read RKNN model {model}")
    try:
        runtime = _load_rcdl()
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"could not import RCDL and its vendor runtime: {exc}") from exc

    render = _render_device()
    if render is None:
        raise RuntimeError("RKNPU render device was not found")
    if not _read_write(render):
        raise RuntimeError(f"RKNPU requires read/write access to {render}")
    if require_video or require_rga:
        if not runtime.rga_available():
            raise RuntimeError("RGA requires a usable RCDL RGA backend")
        if not _read_write(Path("/dev/rga")):
            raise RuntimeError("RGA requires read/write access to /dev/rga")
    if require_video:
        if not runtime.mpp_available():
            raise RuntimeError("video mode requires an RCDL build with MPP support")
        for device in (Path("/dev/mpp_service"), Path("/dev/dma_heap") / dma_heap):
            if not _read_write(device):
                raise RuntimeError(f"video mode requires read/write access to {device}")


def model_detections(runtime, results) -> list[Detection]:
    """Convert RCDL results to detections with COCO class names."""
    return [
        Detection(item.x1, item.y1, item.x2, item.y2, item.score,
                  runtime.coco_class_name(item.class_id))
        for item in results
    ]


class RcdlDetector:
    """One RKNN context on one NPU core, detecting objects in images."""

    def __init__(
        self, model: Path, core: int, confidence: float, preprocessor: str = "auto",
    ) -> None:
        """Load `model` on NPU core `core` (0-2) with a confidence threshold."""
        self._rcdl = _load_rcdl()
        cores = self._rcdl.NpuCore
        core_mask = (cores.CORE_0, cores.CORE_1, cores.CORE_2)[core]
        self._engine = self._rcdl.Engine(str(model), core=core_mask)
        self._detector = self._engine.detector(
            model_input="rgb888", conf_thresh=confidence, backend=preprocessor,
        )

    def infer(self, frame: ImageFrame) -> list[Detection]:
        """Detect objects in an RGB8 or BGR8 frame."""
        format_name = {"bgr8": "bgr888", "rgb8": "rgb888"}[frame.encoding]
        # RCDL 0.2.1's nanobind array parameter requires writable storage.
        pixels = frame.pixels if frame.pixels.flags.writeable else frame.pixels.copy()
        results = self._rcdl.detect(self._detector, pixels, format_name)
        return model_detections(self._rcdl, results)
