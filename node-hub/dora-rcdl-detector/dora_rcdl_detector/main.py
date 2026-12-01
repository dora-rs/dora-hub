"""Dora entry point for the Rockchip detector."""

import os
from pathlib import Path

from dora import Node

from .backend import RcdlDetector, check_runtime
from .images import run_images
from .video import create_video_driver, run_video


def main() -> None:
    """Run the detector node, configured from environment variables.

    `MODE=image` detects objects in the `image` input; `MODE=video` decodes
    H.264 chunks from the `video` input. See the README for every variable.

    Raises:
        ValueError: If a variable has an invalid value.

    """
    model_value = os.environ.get("MODEL", "")
    model = Path(model_value)
    if not model.is_absolute():
        raise ValueError("MODEL must be an absolute path to the RKNN model")
    mode = os.environ.get("MODE", "image")
    if mode not in {"image", "video"}:
        raise ValueError("MODE must be image or video")
    confidence = float(os.environ.get("CONFIDENCE", "0.25"))
    if not 0 <= confidence <= 1:
        raise ValueError("CONFIDENCE must be in [0, 1]")
    preprocessor = os.environ.get("PREPROCESSOR", "auto")
    if preprocessor not in {"auto", "cpu", "rga"}:
        raise ValueError("PREPROCESSOR must be auto, cpu, or rga")

    workers = int(os.environ.get("WORKERS", "1"))
    capacity = int(os.environ.get("QUEUE_PER_STREAM", "4"))
    deadline_ms = int(os.environ.get("DEADLINE_MS", "250"))
    policy = os.environ.get("SCHEDULER", "fifo")
    if workers not in (1, 2, 3):
        raise ValueError("WORKERS must be 1, 2, or 3 on RK3588")
    if capacity < 1 or deadline_ms < 1:
        raise ValueError("QUEUE_PER_STREAM and DEADLINE_MS must be positive")
    report = os.environ.get("REPORT_METRICS", "0") == "1"

    if mode == "video":
        dma_heap = os.environ.get("DMA_HEAP", "system")
        if dma_heap not in {"system", "system-dma32"}:
            raise ValueError("DMA_HEAP must be system or system-dma32")
        check_runtime(model, require_video=True, dma_heap=dma_heap)
        driver = create_video_driver(model, workers, confidence, dma_heap)
        run_video(Node(), driver)
        return

    check_runtime(model, require_video=False, require_rga=preprocessor == "rga")

    def make_worker(core):
        return RcdlDetector(model, core, confidence, preprocessor)

    run_images(Node(), make_worker, workers, capacity, policy, deadline_ms * 1_000_000, report)


if __name__ == "__main__":
    main()
