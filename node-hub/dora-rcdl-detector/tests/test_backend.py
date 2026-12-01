"""Tests for the RK3588 preflight checks and the RCDL detector wrapper."""

from types import SimpleNamespace

import numpy as np
import pytest
from dora_vision_common.contract import Detection, ImageFrame

from dora_rcdl_detector import backend


def test_preflight_diagnoses_incompatible_board(tmp_path, monkeypatch):
    """A board that is not an RK3588 is named in the error."""
    monkeypatch.setattr(backend, "_compatible_board", lambda: False)
    with pytest.raises(RuntimeError, match="RK3588"):
        backend.check_runtime(tmp_path / "test.rknn", False)


def test_preflight_reports_missing_runtime(tmp_path, monkeypatch):
    """A missing vendor runtime library is named in the error."""
    model = tmp_path / "test.rknn"
    model.touch()

    def missing():
        raise ImportError("cannot load librknnrt.so")

    monkeypatch.setattr(backend, "_compatible_board", lambda: True)
    monkeypatch.setattr(backend, "_load_rcdl", missing)
    with pytest.raises(RuntimeError, match="librknnrt"):
        backend.check_runtime(model, False)


def test_video_preflight_reports_missing_dma_heap(tmp_path, monkeypatch):
    """Video mode names the DMA heap it cannot open."""
    model = tmp_path / "test.rknn"
    model.touch()
    monkeypatch.setattr(backend, "_compatible_board", lambda: True)
    monkeypatch.setattr(backend, "_load_rcdl", lambda: SimpleNamespace(mpp_available=lambda: True, rga_available=lambda: True))
    monkeypatch.setattr(backend, "_render_device", lambda: tmp_path / "render")
    monkeypatch.setattr(backend, "_read_write", lambda path: path.name != "system")
    with pytest.raises(RuntimeError, match="/dev/dma_heap/system"):
        backend.check_runtime(model, True)


@pytest.mark.parametrize("encoding, label", [("rgb8", "RGB"), ("bgr8", "BGR")])
def test_rgb_and_bgr_select_vendor_format(encoding, label, monkeypatch):
    """RGB8 and BGR8 frames are passed to RCDL in the matching pixel format."""
    class Engine:
        def __init__(self, path, core):
            pass

        def detector(self, **params):
            return params

    def detect(pipeline, image, fmt):
        box = SimpleNamespace(x1=0., y1=0., x2=2., y2=1., score=.75)
        return [SimpleNamespace(**vars(box), class_id={"rgb888": 0, "bgr888": 1}[fmt])]

    monkeypatch.setattr(backend, "_load_rcdl", lambda: SimpleNamespace(
        Engine=Engine,
        NpuCore=SimpleNamespace(CORE_0=0, CORE_1=1, CORE_2=2),
        detect=detect,
        coco_class_name=lambda index: ("RGB", "BGR")[index],
    ))
    detector = backend.RcdlDetector("test.rknn", core=0, confidence=.25)
    assert detector.infer(ImageFrame(np.zeros((1, 2, 3), np.uint8), encoding, {})) == [
        Detection(0., 0., 2., 1., .75, label),
    ]


@pytest.mark.parametrize("video", [False, True])
def test_preflight_requires_compiled_rga_when_forced(tmp_path, monkeypatch, video):
    """Video mode and PREPROCESSOR=rga fail without a usable RGA backend."""
    model = tmp_path / "test.rknn"
    model.touch()
    monkeypatch.setattr(backend, "_compatible_board", lambda: True)
    monkeypatch.setattr(backend, "_load_rcdl", lambda: SimpleNamespace(
        mpp_available=lambda: True, rga_available=lambda: False,
    ))
    monkeypatch.setattr(backend, "_render_device", lambda: tmp_path / "render")
    monkeypatch.setattr(backend, "_read_write", lambda path: True)
    with pytest.raises(RuntimeError, match="RGA"):
        backend.check_runtime(model, video, require_rga=not video)
