"""Unit & OpenCV reference parity tests for O-03 (dora-image-undistort)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from dora_image_undistort.core import CameraUndistorter, UndistortConfig


def _make_checkerboard(width: int = 320, height: int = 240, sq: int = 20) -> np.ndarray:
    yy, xx = np.indices((height, width))
    pattern = (((xx // sq) + (yy // sq)) % 2).astype(np.uint8) * 200 + 25
    img = np.stack([pattern, np.roll(pattern, 5, axis=1), 255 - pattern], axis=-1)
    return np.ascontiguousarray(img, dtype=np.uint8)


def test_o03_pinhole_matches_opencv_undistort() -> None:
    w, h = 320, 240
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.array([-0.2, 0.08, 0.001, -0.002, 0.0], dtype=np.float64)
    cfg = UndistortConfig.from_dict(
        {
            "camera_model": "pinhole",
            "width": w,
            "height": h,
            "camera_matrix": k.tolist(),
            "distortion_coeffs": d.tolist(),
            "use_optimal_new_camera_matrix": False,
        }
    )
    undist = CameraUndistorter(cfg)
    img = _make_checkerboard(w, h)

    got = undist.undistort(img)
    ref = cv2.undistort(img, k, d)

    # CV_16SC2 fixed-point remap vs float cv2.undistort should agree closely
    mae = float(np.mean(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
    assert mae < 0.5, f"Pinhole MAE too large: {mae}"

    meta = undist.output_intrinsics_metadata()
    assert meta["camera_model"] == "pinhole"
    assert len(meta["camera_matrix"]) == 9
    assert meta["focal"] == [300.0, 300.0]
    assert meta["principal_point"] == [160.0, 120.0]
    assert all(c == 0.0 for c in meta["distortion_coeffs"])


def test_o03_fisheye_matches_opencv_fisheye() -> None:
    w, h = 320, 240
    k = np.array([[220.0, 0.0, 160.0], [0.0, 220.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.array([-0.05, 0.01, -0.002, 0.001], dtype=np.float64)
    cfg = UndistortConfig.from_dict(
        {
            "camera_model": "fisheye",
            "width": w,
            "height": h,
            "camera_matrix": k.tolist(),
            "distortion_coeffs": d.tolist(),
            "use_optimal_new_camera_matrix": False,
        }
    )
    undist = CameraUndistorter(cfg)
    img = _make_checkerboard(w, h)

    got = undist.undistort(img)
    ref = cv2.fisheye.undistortImage(img, k, d, Knew=k)

    mae = float(np.mean(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
    assert mae < 0.5, f"Fisheye MAE too large: {mae}"


def test_o03_resolution_mismatch_rejected() -> None:
    cfg = UndistortConfig.from_dict(
        {
            "camera_model": "pinhole",
            "width": 640,
            "height": 480,
            "camera_matrix": [[600, 0, 320], [0, 600, 240], [0, 0, 1]],
            "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    undist = CameraUndistorter(cfg)
    wrong_img = np.zeros((240, 320, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Resolution mismatch"):
        undist.undistort(wrong_img)


def test_o03_optimal_new_camera_matrix_and_smoke() -> None:
    from dora_image_undistort.main import main as node_main

    for model, dist in [
        ("pinhole", [-0.2, 0.05, 0.0, 0.0, 0.0]),
        ("fisheye", [-0.05, 0.01, 0.0, 0.0]),
    ]:
        cfg = UndistortConfig.from_dict(
            {
                "camera_model": model,
                "width": 160,
                "height": 120,
                "camera_matrix": [[150, 0, 80], [0, 150, 60], [0, 0, 1]],
                "distortion_coeffs": dist,
                "use_optimal_new_camera_matrix": True,
                "alpha": 0.5,
            }
        )
        undist = CameraUndistorter(cfg)
        out = undist.undistort(_make_checkerboard(160, 120))
        assert out.shape == (120, 160, 3)

    # dora-hub standard smoke test: running main() outside Dora raises RuntimeError
    with pytest.raises(RuntimeError):
        node_main()


def test_o03_depth_undistort_nearest_no_ghost_values() -> None:
    cfg = UndistortConfig.from_dict(
        {
            "camera_model": "pinhole",
            "width": 160,
            "height": 120,
            "camera_matrix": [[150, 0, 80], [0, 150, 60], [0, 0, 1]],
            "distortion_coeffs": [-0.2, 0.05, 0.0, 0.0, 0.0],
        }
    )
    undist = CameraUndistorter(cfg)
    depth = np.full((120, 160), 5000, dtype=np.uint16)
    depth[40:80, 50:110] = 1500
    rect_d = undist.undistort_depth(depth)
    # INTER_NEAREST guarantees ONLY exact {0, 1500, 5000} values exist (zero flying pixels!)
    assert set(np.unique(rect_d).tolist()).issubset({0, 1500, 5000})


def test_o03_output_encoding_bgr_rgb_conversion() -> None:
    from dora_image_undistort.core import convert_image_encoding

    bgr = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    rgb, enc_rgb = convert_image_encoding(bgr, "bgr8", "rgb8")
    assert enc_rgb == "rgb8"
    assert np.array_equal(rgb[0, 0], [30, 20, 10])

    back_bgr, enc_bgr = convert_image_encoding(rgb, "rgb8", "bgr8")
    assert enc_bgr == "bgr8"
    assert np.array_equal(back_bgr, bgr)

    same, enc_auto = convert_image_encoding(bgr, "bgr8", "auto")
    assert enc_auto == "bgr8" and np.array_equal(same, bgr)

    with pytest.raises(ValueError, match="Unsupported output_encoding"):
        UndistortConfig.from_dict(
            {
                "camera_model": "pinhole",
                "width": 160,
                "height": 120,
                "camera_matrix": [[150, 0, 80], [0, 150, 60], [0, 0, 1]],
                "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                "output_encoding": "yuv420",
            }
        )


def test_o03_loads_dora_hub_issue7_intrinsics_yml() -> None:
    cfg = UndistortConfig.from_dict(
        {
            "contract_version": "1.0.0",
            "robot": "mickrobot-sim",
            "cameras": [
                {
                    "frame": "camera_front",
                    "width": 640,
                    "height": 480,
                    "fx": 600.0,
                    "fy": 605.0,
                    "cx": 320.0,
                    "cy": 240.0,
                    "distortion": {"model": "plumb_bob", "d": [-0.1, 0.02, 0.0, 0.0, 0.0]},
                }
            ],
        }
    )
    assert cfg.frame_id == "camera_front"
    assert cfg.camera_model == "pinhole"
    assert cfg.camera_matrix[0, 0] == 600.0 and cfg.camera_matrix[1, 1] == 605.0
    assert np.allclose(cfg.distortion_coeffs, [-0.1, 0.02, 0.0, 0.0, 0.0])


def test_o03_loads_issue7_multi_camera_and_fisheye_equidistant() -> None:
    cfg = UndistortConfig.from_dict(
        {
            "contract_version": "1.0.0",
            "camera_frame": "camera_fisheye_rear",
            "cameras": [
                {
                    "frame": "camera_front",
                    "width": 640,
                    "height": 480,
                    "fx": 600.0,
                    "fy": 600.0,
                    "cx": 320.0,
                    "cy": 240.0,
                    "distortion": {"model": "plumb_bob", "d": [0.0, 0.0, 0.0, 0.0, 0.0]},
                },
                {
                    "frame": "camera_fisheye_rear",
                    "width": 320,
                    "height": 240,
                    "fx": 180.0,
                    "fy": 180.0,
                    "cx": 160.0,
                    "cy": 120.0,
                    "distortion": {"model": "equidistant", "d": [-0.04, 0.01, 0.0, 0.0]},
                },
            ],
        }
    )
    assert cfg.frame_id == "camera_fisheye_rear"
    assert cfg.camera_model == "fisheye"
    assert cfg.width == 320 and cfg.height == 240
    assert cfg.distortion_coeffs.size == 4


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"camera_model": "omnidir"}, "Unsupported camera_model"),
        ({"width": 0}, "Invalid image size"),
        ({"height": -10}, "Invalid image size"),
        ({"camera_matrix": [[0.0, 0, 160], [0, 300, 120], [0, 0, 1]]}, "positive"),
        ({"camera_matrix": [[np.nan, 0, 160], [0, 300, 120], [0, 0, 1]]}, "Invalid camera_matrix"),
        ({"distortion_coeffs": [0.0, np.nan, 0.0, 0.0, 0.0]}, "NaN or Inf"),
        ({"camera_model": "fisheye", "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]}, "exactly 4"),
        ({"camera_model": "pinhole", "distortion_coeffs": [0.0, 0.0, 0.0]}, "4/5/8/12/14"),
        ({"interpolation": "bicubic_invalid"}, "Unsupported interpolation"),
    ],
)
def test_o03_config_validation_rejects_invalid_params(overrides: dict, match: str) -> None:
    base = {
        "camera_model": "pinhole",
        "width": 320,
        "height": 240,
        "camera_matrix": [[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]],
        "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    base.update(overrides)
    with pytest.raises(ValueError, match=match):
        UndistortConfig.from_dict(base)


def test_o03_zero_distortion_is_identity_and_mono8_supported() -> None:
    cfg = UndistortConfig.from_dict(
        {
            "camera_model": "pinhole",
            "width": 64,
            "height": 48,
            "camera_matrix": [[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]],
            "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "interpolation": "linear",
        }
    )
    undist = CameraUndistorter(cfg)
    rgb = _make_checkerboard(64, 48, sq=8)
    assert np.array_equal(undist.undistort(rgb), rgb)

    mono = rgb[:, :, 0]
    rect_mono = undist.undistort(mono)
    assert rect_mono.shape == (48, 64)
    assert np.array_equal(rect_mono, mono)


def test_o03_depth_float32_and_shape_validation() -> None:
    cfg = UndistortConfig.from_dict(
        {
            "camera_model": "pinhole",
            "width": 80,
            "height": 60,
            "camera_matrix": [[75.0, 0.0, 40.0], [0.0, 75.0, 30.0], [0.0, 0.0, 1.0]],
            "distortion_coeffs": [-0.1, 0.02, 0.0, 0.0, 0.0],
        }
    )
    undist = CameraUndistorter(cfg)
    depth_f32 = np.full((60, 80), 2.25, dtype=np.float32)
    rect_f32 = undist.undistort_depth(depth_f32)
    assert rect_f32.dtype == np.float32 and rect_f32.shape == (60, 80)
    assert set(np.unique(rect_f32).tolist()).issubset({0.0, 2.25})

    with pytest.raises(ValueError, match="Expected 2D depth map"):
        undist.undistort_depth(np.zeros((60, 80, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="Depth resolution mismatch"):
        undist.undistort_depth(np.zeros((30, 40), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected 2D or 3D image"):
        undist.undistort(np.zeros((80,), dtype=np.uint8))


def test_o03_arrow_image_codec_zero_copy_and_compressed_roundtrip() -> None:
    from dora_image_undistort._common import (
        HeaderBuilder,
        decode_image,
        encode_image,
        validate_header,
    )

    img = _make_checkerboard(64, 48, sq=8)
    arr = encode_image(img, encoding="bgr8")
    dec, enc = decode_image(arr, {"width": 64, "height": 48, "encoding": "bgr8"})
    assert enc == "bgr8" and np.array_equal(dec, img)

    png_arr = encode_image(img, encoding="png")
    dec_png, enc_png = decode_image(png_arr, {"encoding": "png"})
    assert enc_png == "bgr8" and np.array_equal(dec_png, img)

    with pytest.raises(ValueError, match="size mismatch"):
        decode_image(arr, {"width": 32, "height": 32, "encoding": "bgr8"})

    hb = HeaderBuilder(source="o03_image_undistort", default_frame_id="camera_color_optical_frame")
    meta = hb.build(
        stamp_ns=1_000_000_000,
        validity="stale",
        reason="upstream_stale",
        in_meta={"task_id": "t_o03", "sent_wall_ns": 12345},
    )
    assert validate_header(meta) == []
    assert meta["execution_device"] == "cpu"
    assert meta["error_code"] == "E_STALE"
    assert meta["task_id"] == "t_o03" and meta["sent_wall_ns"] == 12345


def test_o03_manifest_and_default_config_valid() -> None:
    from pathlib import Path

    import yaml

    node_root = Path(__file__).resolve().parent.parent
    manifest = yaml.safe_load((node_root / "dora-node.yml").read_text(encoding="utf-8"))
    assert manifest["apiVersion"] == 1
    assert manifest["name"] == "dora-image-undistort"
    assert manifest["entrypoint"] == "dora-image-undistort"
    assert "image" in manifest["inputs"] and "image" in manifest["outputs"]

    raw_cfg = yaml.safe_load((node_root / "config.yaml").read_text(encoding="utf-8"))
    cfg = UndistortConfig.from_dict(raw_cfg)
    undist = CameraUndistorter(cfg)
    assert undist.output_intrinsics_metadata()["camera_model"] == cfg.camera_model
