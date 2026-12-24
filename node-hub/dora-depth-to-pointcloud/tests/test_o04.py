"""Unit & Open3D reference parity tests for O-04 (dora-depth-to-pointcloud)."""

from __future__ import annotations

import numpy as np
import pytest

from dora_depth_to_pointcloud.core import DepthToPointCloudConfig, DepthToPointCloudConverter


def test_o04_backprojection_and_invalid_depth_counting() -> None:
    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 4,
            "height": 3,
            "fx": 100.0,
            "fy": 100.0,
            "cx": 2.0,
            "cy": 1.0,
            "min_depth": 0.2,
            "max_depth": 5.0,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    depth = np.array(
        [
            [0.0, np.nan, np.inf, 0.05],  # 1 zero, 2 nonfinite, 1 below min
            [1.0, 2.0, 6.0, -1.0],  # 2 valid, 1 above max, 1 neg
            [3.0, 4.0, 2.5, 0.5],  # 4 valid
        ],
        dtype=np.float32,
    )
    res = conv.convert(depth)
    assert res.total_pixels == 12
    assert res.valid_points == 6
    assert res.invalid_points == 6
    assert res.nonfinite_count == 2
    assert res.zero_or_neg_count == 2
    assert res.out_of_range_count == 2

    # Verify optical frame formula at (v=1, u=0, z=1.0): x=(0-2)*1/100=-0.02, y=(1-1)*1/100=0, z=1.0
    assert np.allclose(res.points_xyz[0], [-0.02, 0.0, 1.0], atol=1e-6)


def test_o04_with_color_bgr_to_rgb() -> None:
    cfg = DepthToPointCloudConfig.from_dict(
        {"width": 2, "height": 2, "fx": 50.0, "fy": 50.0, "cx": 1.0, "cy": 1.0, "with_color": True}
    )
    conv = DepthToPointCloudConverter(cfg)
    depth = np.array([[1.0, 0.0], [2.0, 1.5]], dtype=np.float32)
    bgr = np.array([[[10, 20, 30], [0, 0, 0]], [[40, 50, 60], [70, 80, 90]]], dtype=np.uint8)
    res = conv.convert(depth, color_image=bgr, color_encoding="bgr8")
    assert res.valid_points == 3
    assert res.colors_rgb is not None
    assert np.array_equal(res.colors_rgb[0], [30, 20, 10])


def test_o04_matches_open3d_reference() -> None:
    o3d = pytest.importorskip("open3d")

    w, h = 64, 48
    fx, fy, cx, cy = 525.0, 525.0, 31.5, 23.5
    rng = np.random.default_rng(42)
    depth_mm = rng.integers(500, 4500, size=(h, w), dtype=np.uint16)
    depth_mm[0:5, 0:5] = 0
    depth_mm[10:15, 10:15] = 9000  # above depth_trunc=5.0m

    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": w,
            "height": h,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "depth_scale": 0.001,
            "min_depth": 0.0001,
            "max_depth": 5.0,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    res = conv.convert(depth_mm.astype(np.float32) * np.float32(0.001))

    o3d_depth = o3d.geometry.Image(depth_mm)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
    o3d_pcd = o3d.geometry.PointCloud.create_from_depth_image(
        o3d_depth, intrinsic, depth_scale=1000.0, depth_trunc=5.0, stride=1
    )
    ref_pts = np.asarray(o3d_pcd.points, dtype=np.float32)

    assert res.points_xyz.shape == ref_pts.shape
    max_err = float(np.max(np.abs(res.points_xyz - ref_pts)))
    assert max_err < 1e-5, f"Open3D parity max error {max_err} exceeded 1e-5 m"


def test_o04_dynamic_intrinsics_all_invalid_and_smoke() -> None:
    from dora_depth_to_pointcloud.main import main as node_main

    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 4,
            "height": 4,
            "fx": 100.0,
            "fy": 100.0,
            "cx": 2.0,
            "cy": 2.0,
            "allow_metadata_intrinsics": True,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    changed = conv.update_intrinsics_from_metadata(
        {"focal": [200.0, 200.0], "principal_point": [1.0, 1.0]}
    )
    assert changed is True
    assert cfg.fx == 200.0 and cfg.cx == 1.0

    # All invalid depth -> 0 valid points, full invalid count
    res = conv.convert(np.zeros((4, 4), dtype=np.float32))
    assert res.valid_points == 0 and res.invalid_points == 16

    with pytest.raises(RuntimeError):
        node_main()


def test_o04_loads_dora_hub_issue7_intrinsics_yml() -> None:
    cfg = DepthToPointCloudConfig.from_dict(
        {
            "contract_version": "1.0.0",
            "cameras": [
                {
                    "frame": "camera_front",
                    "width": 640,
                    "height": 480,
                    "fx": 590.0,
                    "fy": 595.0,
                    "cx": 318.0,
                    "cy": 242.0,
                    "distortion": {"model": "plumb_bob", "d": [0, 0, 0, 0, 0]},
                }
            ],
        }
    )
    assert cfg.frame_id == "camera_front"
    assert cfg.fx == 590.0 and cfg.fy == 595.0 and cfg.cx == 318.0 and cfg.cy == 242.0


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"width": 0}, "Invalid dimensions"),
        ({"height": -1}, "Invalid dimensions"),
        ({"fx": 0.0}, "positive"),
        ({"fy": -100.0}, "positive"),
        ({"stride": 0}, "stride must be in"),
        ({"stride": 65}, "stride must be in"),
        ({"fx": float("nan")}, "finite"),
        ({"min_depth": float("nan")}, "finite"),
        ({"max_depth": float("inf")}, "finite"),
        ({"depth_scale": 0.0}, "depth_scale must be positive"),
        ({"output_format": "pcd"}, "Unsupported output_format"),
        ({"min_depth": -0.5}, "Invalid depth bounds"),
        ({"min_depth": 5.0, "max_depth": 5.0}, "Invalid depth bounds"),
    ],
)
def test_o04_config_validation_rejects_invalid_params(overrides: dict, match: str) -> None:
    base = {"width": 64, "height": 48, "fx": 60.0, "fy": 60.0, "cx": 32.0, "cy": 24.0}
    base.update(overrides)
    with pytest.raises(ValueError, match=match):
        DepthToPointCloudConfig.from_dict(base)


def test_o04_stride_subsampling_and_rgb8_passthrough() -> None:
    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 8,
            "height": 6,
            "fx": 100.0,
            "fy": 100.0,
            "cx": 4.0,
            "cy": 3.0,
            "stride": 2,
            "with_color": True,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    depth = np.full((6, 8), 2.0, dtype=np.float32)
    rgb = np.full((6, 8, 3), [12, 34, 56], dtype=np.uint8)
    res = conv.convert(depth, color_image=rgb, color_encoding="rgb8")
    assert res.total_pixels == 12  # (6/2) * (8/2)
    assert res.valid_points == 12 and res.invalid_points == 0
    assert res.colors_rgb is not None
    assert np.array_equal(res.colors_rgb[0], [12, 34, 56])
    # At (v=0, u=0, z=2.0): x=(0-4)*2/100=-0.08, y=(0-3)*2/100=-0.06, z=2.0
    assert np.allclose(res.points_xyz[0], [-0.08, -0.06, 2.0], atol=1e-6)


def test_o04_color_matching_handles_out_of_order_timestamps() -> None:
    from collections import deque

    from dora_depth_to_pointcloud.main import _find_matching_color

    empty_img, _, empty_gap = _find_matching_color(deque(), 1_000_000_000)
    assert empty_img is None and np.isinf(empty_gap)

    img_a = np.full((2, 2, 3), 10, dtype=np.uint8)
    img_b = np.full((2, 2, 3), 20, dtype=np.uint8)
    img_c = np.full((2, 2, 3), 30, dtype=np.uint8)
    # Deliberately out-of-order arrival timestamps
    buf: deque[tuple[int, np.ndarray, str]] = deque(
        [
            (1_060_000_000, img_c, "bgr8"),
            (1_000_000_000, img_a, "rgb8"),
            (1_030_000_000, img_b, "bgr8"),
        ]
    )
    best_img, best_enc, gap_ms = _find_matching_color(buf, 1_002_000_000)
    assert best_img is img_a and best_enc == "rgb8" and np.isclose(gap_ms, 2.0)

    stale_img, _, stale_gap = _find_matching_color(buf, 2_000_000_000)
    assert stale_img is img_c and stale_gap > 500.0


def test_o04_depth_codec_uint16_float32_and_errors() -> None:
    import pyarrow as pa

    from dora_depth_to_pointcloud._common import decode_depth

    d_mm = np.array([[1000, 2500], [0, 3000]], dtype=np.uint16)
    out_m, dtype_u16 = decode_depth(
        pa.array(d_mm.ravel(), type=pa.uint16()), {"width": 2, "height": 2}, depth_scale=0.001
    )
    assert dtype_u16 == "uint16"
    assert np.allclose(out_m, [[1.0, 2.5], [0.0, 3.0]])

    d_f32 = np.array([[1.25, 2.5], [np.nan, 0.0]], dtype=np.float32)
    out_f, dtype_f32 = decode_depth(
        pa.array(d_f32.ravel(), type=pa.float32()), {"width": 2, "height": 2}
    )
    assert dtype_f32 == "float32"
    assert np.isclose(out_f[0, 0], 1.25) and np.isnan(out_f[1, 0])

    with pytest.raises(ValueError, match="Empty depth"):
        decode_depth(pa.array([], type=pa.uint16()), {"width": 2, "height": 2})
    with pytest.raises(ValueError, match="size mismatch"):
        decode_depth(pa.array([1000, 2000], type=pa.uint16()), {"width": 2, "height": 2})


def test_o04_all_pointcloud_formats_roundtrip_and_zero_copy_views() -> None:
    from dora_depth_to_pointcloud._common import decode_pointcloud_xyz, encode_pointcloud_xyz

    pts = np.array([[1.0, -0.5, 2.0], [0.2, 0.3, 4.5]], dtype=np.float32)
    cols = np.array([[255, 0, 0], [0, 255, 128]], dtype=np.uint8)

    for fmt, expected_dec in [
        ("dora_xyz", "dora_flat_3"),
        ("dora_xyzrgb", "dora_xyzrgb"),
        ("dora_nav_xyzi", "dora_nav_xyzi"),
    ]:
        arr = encode_pointcloud_xyz(
            pts, colors_rgb=cols, output_format=fmt, seq=7, stamp_ns=1_500_000_000
        )
        dec_pts, dec_fmt, dec_ts = decode_pointcloud_xyz(arr)
        assert dec_fmt == expected_dec
        assert np.allclose(dec_pts, pts)
        if fmt == "dora_nav_xyzi":
            assert dec_ts == 1_500_000_000
            # Zero-copy strided view over Arrow uint8 buffer (no full-cloud tobytes copy)
            assert dec_pts.base is not None


def test_o04_shape_mismatch_and_metadata_intrinsics_guard() -> None:
    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 4,
            "height": 3,
            "fx": 100.0,
            "fy": 100.0,
            "cx": 2.0,
            "cy": 1.0,
            "allow_metadata_intrinsics": False,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    assert (
        conv.update_intrinsics_from_metadata({"camera_matrix": [200, 0, 2, 0, 200, 1, 0, 0, 1]})
        is False
    )

    with pytest.raises(ValueError, match="Depth resolution mismatch"):
        conv.convert(np.ones((4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="does not match depth"):
        conv.convert(
            np.ones((3, 4), dtype=np.float32), color_image=np.zeros((2, 2, 3), dtype=np.uint8)
        )


def test_o04_manifest_and_default_config_valid() -> None:
    from pathlib import Path

    import yaml

    node_root = Path(__file__).resolve().parent.parent
    manifest = yaml.safe_load((node_root / "dora-node.yml").read_text(encoding="utf-8"))
    assert manifest["apiVersion"] == 1
    assert manifest["name"] == "dora-depth-to-pointcloud"
    assert "depth" in manifest["inputs"] and "pointcloud" in manifest["outputs"]

    raw_cfg = yaml.safe_load((node_root / "config.yaml").read_text(encoding="utf-8"))
    cfg = DepthToPointCloudConfig.from_dict(raw_cfg)
    assert cfg.max_stale_ms >= cfg.sync_window_ms


def test_o04_packaged_default_config_and_entrypoint_outside_source_tree(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    from dora_depth_to_pointcloud.main import load_runtime_config

    work_dir = Path(str(tmp_path))
    monkeypatch.delenv("CONFIG_PATH", raising=False)
    monkeypatch.delenv("WITH_COLOR", raising=False)
    monkeypatch.delenv("OUTPUT_FORMAT", raising=False)
    monkeypatch.chdir(work_dir)

    cfg = load_runtime_config()
    assert cfg.width > 0 and cfg.height > 0

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CONFIG_PATH", "WITH_COLOR", "OUTPUT_FORMAT")
    }
    exe = shutil.which("dora-depth-to-pointcloud")
    cmd = [exe] if exe else [sys.executable, "-m", "dora_depth_to_pointcloud.main"]
    proc = subprocess.run(cmd, cwd=work_dir, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "FileNotFoundError" not in proc.stderr
    assert "config.yaml" not in proc.stderr


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        ("rejected", "upstream_depth_crc_fail"),
        ("unpaired", "camera_sync_offset"),
        ("low_confidence", "noisy_ir_pattern"),
        ("stale", "depth_frame_delayed"),
        ("rejected", ""),
    ],
)
def test_o04_preserves_upstream_degraded_validity_on_nonempty_depth(
    status: str, reason: str
) -> None:
    from collections import deque

    import pyarrow as pa

    from dora_depth_to_pointcloud._common import (
        VALIDITY_ERROR_CODES,
        HeaderBuilder,
        validate_header,
    )
    from dora_depth_to_pointcloud.main import process_depth_event

    cfg = DepthToPointCloudConfig.from_dict(
        {"width": 4, "height": 3, "fx": 50.0, "fy": 50.0, "cx": 2.0, "cy": 1.5}
    )
    conv = DepthToPointCloudConverter(cfg)
    hb = HeaderBuilder(
        source="o04_depth_to_pointcloud", default_frame_id="camera_depth_optical_frame"
    )
    depth_mm = np.full((3, 4), 1500, dtype=np.uint16)
    in_meta = {
        "stamp_ns": 1_763_600_000_000_000_000,
        "width": 4,
        "height": 3,
        "validity": status,
        "reason": reason,
        "task_id": "trace_o04",
    }
    payload, out_meta, val, rsn = process_depth_event(
        pa.array(depth_mm.ravel(), type=pa.uint16()), in_meta, conv, hb, deque()
    )
    assert len(payload) == 12 * 3
    assert val == status and out_meta["validity"] == status
    assert out_meta["error_code"] == VALIDITY_ERROR_CODES[status]
    assert out_meta["task_id"] == "trace_o04"
    assert validate_header(out_meta) == []
    if reason:
        assert rsn == reason and out_meta["reason"] == reason
    else:
        assert out_meta["reason"] == f"upstream_depth_{status}"


def test_o04_preserves_degraded_color_validity_and_rejects_nonfinite_metadata_intrinsics() -> None:
    from collections import deque

    import pyarrow as pa

    from dora_depth_to_pointcloud._common import HeaderBuilder, validate_header
    from dora_depth_to_pointcloud.main import process_depth_event

    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 4,
            "height": 3,
            "fx": 50.0,
            "fy": 50.0,
            "cx": 2.0,
            "cy": 1.5,
            "with_color": True,
            "output_format": "dora_xyzrgb",
            "allow_metadata_intrinsics": True,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    # Non-finite dynamic metadata intrinsics must be ignored without corrupting LUT
    assert (
        conv.update_intrinsics_from_metadata(
            {"focal": [float("inf"), 50.0], "principal_point": [float("nan"), 1.5]}
        )
        is False
    )
    assert (
        conv.update_intrinsics_from_metadata(
            {"camera_matrix": [float("inf"), 0, 2, 0, 50, float("nan"), 0, 0, 1]}
        )
        is False
    )
    assert cfg.fx == 50.0 and cfg.cx == 2.0

    hb = HeaderBuilder(
        source="o04_depth_to_pointcloud", default_frame_id="camera_depth_optical_frame"
    )
    ts = 1_763_600_000_000_000_000
    depth_mm = np.full((3, 4), 1500, dtype=np.uint16)
    color_img = np.full((3, 4, 3), 100, dtype=np.uint8)

    # Rejected upstream color frame must not be washed to "ok" and falls back to xyz
    rej_buf: deque = deque([(ts, color_img, "bgr8", "rejected", "o03_crc_fail")])
    _, meta_rej, val_rej, rsn_rej = process_depth_event(
        pa.array(depth_mm.ravel(), type=pa.uint16()),
        {"stamp_ns": ts, "width": 4, "height": 3},
        conv,
        hb,
        rej_buf,
    )
    assert val_rej == "rejected" and rsn_rej == "o03_crc_fail"
    assert meta_rej["output_format"] == "dora_xyz"
    assert validate_header(meta_rej) == []

    # Low-confidence color frame still colorizes but propagates low_confidence + reason
    lc_buf: deque = deque([(ts, color_img, "bgr8", "low_confidence", "o03_low_light")])
    _, meta_lc, val_lc, rsn_lc = process_depth_event(
        pa.array(depth_mm.ravel(), type=pa.uint16()),
        {"stamp_ns": ts, "width": 4, "height": 3},
        conv,
        hb,
        lc_buf,
    )
    assert val_lc == "low_confidence" and rsn_lc == "o03_low_light"
    assert meta_lc["output_format"] == "dora_xyzrgb"
    assert validate_header(meta_lc) == []


def test_o04_uint16_arrow_null_preserves_mm_scale_and_masks_null() -> None:
    from collections import deque

    import pyarrow as pa

    from dora_depth_to_pointcloud._common import (
        HeaderBuilder,
        decode_pointcloud_xyz,
        validate_header,
    )
    from dora_depth_to_pointcloud.main import process_depth_event

    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 2,
            "height": 2,
            "fx": 100.0,
            "fy": 100.0,
            "cx": 1.0,
            "cy": 1.0,
            "depth_scale": 0.001,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    hb = HeaderBuilder(
        source="o04_depth_to_pointcloud", default_frame_id="camera_depth_optical_frame"
    )

    # uint16 Arrow frame with a null: 1000 must stay 1.0 m (NOT 1000 m), null is masked nonfinite
    arr = pa.array([1000, None, 2000, 0], type=pa.uint16())
    payload, meta, val, _ = process_depth_event(
        arr, {"stamp_ns": 1_000_000_000, "width": 2, "height": 2}, conv, hb, deque()
    )
    assert val == "ok" and validate_header(meta) == []
    assert meta["source_depth_dtype"] == "uint16"
    assert meta["valid_point_count"] == 2
    assert meta["nonfinite_count"] == 1
    assert meta["zero_or_neg_count"] == 1
    pts, _, _ = decode_pointcloud_xyz(payload, meta)
    assert pts.shape == (2, 3)
    assert np.isclose(pts[0, 2], 1.0) and np.isclose(pts[1, 2], 2.0)


def test_o04_nonnumeric_metadata_focal_rejected_without_crashing_next_frame() -> None:
    from collections import deque

    import pyarrow as pa

    from dora_depth_to_pointcloud._common import HeaderBuilder, validate_header
    from dora_depth_to_pointcloud.main import process_depth_event

    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 2,
            "height": 2,
            "fx": 100.0,
            "fy": 100.0,
            "cx": 1.0,
            "cy": 1.0,
            "allow_metadata_intrinsics": True,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    hb = HeaderBuilder(
        source="o04_depth_to_pointcloud", default_frame_id="camera_depth_optical_frame"
    )
    depth_mm = pa.array([1500, 1500, 1500, 1500], type=pa.uint16())

    # Frame 1: non-numeric focal -> cleanly rejected, node does NOT raise
    p1, m1, v1, r1 = process_depth_event(
        depth_mm,
        {"stamp_ns": 1_000_000_000, "width": 2, "height": 2, "focal": ["bad_num", 100.0]},
        conv,
        hb,
        deque(),
    )
    assert v1 == "rejected" and len(p1) == 0 and "invalid_metadata_intrinsics" in r1
    assert validate_header(m1) == []
    assert conv.config.fx == 100.0

    # Frame 2: valid metadata-free frame still runs normally using prior calibration
    p2, m2, v2, _ = process_depth_event(
        depth_mm, {"stamp_ns": 1_033_000_000, "width": 2, "height": 2}, conv, hb, deque()
    )
    assert v2 == "ok" and m2["valid_point_count"] == 4 and len(p2) == 12


def test_o04_rejected_or_failed_frame_cannot_pollute_next_frame_calibration() -> None:
    from collections import deque

    import pyarrow as pa

    from dora_depth_to_pointcloud._common import HeaderBuilder, decode_pointcloud_xyz
    from dora_depth_to_pointcloud.main import process_depth_event

    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 2,
            "height": 2,
            "fx": 100.0,
            "fy": 100.0,
            "cx": 1.0,
            "cy": 1.0,
            "allow_metadata_intrinsics": True,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    hb = HeaderBuilder(
        source="o04_depth_to_pointcloud", default_frame_id="camera_depth_optical_frame"
    )
    depth_mm = pa.array([2000, 2000, 2000, 2000], type=pa.uint16())

    # Frame 1: rejected upstream frame carrying changed intrinsics fx=500 -> must NOT commit
    _, m1, v1, _ = process_depth_event(
        depth_mm,
        {
            "stamp_ns": 1_000_000_000,
            "width": 2,
            "height": 2,
            "focal": [500.0, 500.0],
            "validity": "rejected",
            "reason": "upstream_bad_calib",
        },
        conv,
        hb,
        deque(),
    )
    assert v1 == "rejected" and m1["reason"] == "upstream_bad_calib"
    assert conv.config.fx == 100.0

    # Frame 1b: bad depth decode with changed intrinsics fx=400 -> must NOT commit
    _, _, v1b, _ = process_depth_event(
        pa.array([2000], type=pa.uint16()),  # size mismatch
        {"stamp_ns": 1_016_000_000, "width": 2, "height": 2, "focal": [400.0, 400.0]},
        conv,
        hb,
        deque(),
    )
    assert v1b == "rejected" and conv.config.fx == 100.0

    # Frame 2: clean metadata-free frame must still project with original fx=100.0:
    # pixel (v=0, u=0, z=2.0): x = (0 - 1) * 2.0 / 100.0 = -0.02 (NOT -0.004 from fx=500)
    p2, m2, v2, _ = process_depth_event(
        depth_mm, {"stamp_ns": 1_033_000_000, "width": 2, "height": 2}, conv, hb, deque()
    )
    assert v2 == "ok" and m2["valid_point_count"] == 4
    pts, _, _ = decode_pointcloud_xyz(p2, m2)
    assert np.allclose(pts[0], [-0.02, -0.02, 2.0], atol=1e-6)


def test_o04_failed_empty_rejected_color_not_replaced_by_older_ok_color() -> None:
    from collections import deque

    import pyarrow as pa

    from dora_depth_to_pointcloud._common import HeaderBuilder, encode_image, validate_header
    from dora_depth_to_pointcloud.main import process_depth_event, record_color_event

    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 2,
            "height": 2,
            "fx": 100.0,
            "fy": 100.0,
            "cx": 1.0,
            "cy": 1.0,
            "with_color": True,
            "output_format": "dora_xyzrgb",
            "sync_window_ms": 50.0,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    hb = HeaderBuilder(
        source="o04_depth_to_pointcloud", default_frame_id="camera_depth_optical_frame"
    )
    color_buf: deque = deque(maxlen=16)

    # Good color arrives at t=1000 ms (within 50ms sync window of t=1020 ms)
    good_img = np.full((2, 2, 3), 200, dtype=np.uint8)
    ok1, _ = record_color_event(
        encode_image(good_img, "bgr8"),
        {"stamp_ns": 1_000_000_000, "width": 2, "height": 2, "encoding": "bgr8"},
        cfg,
        color_buf,
    )
    assert ok1 is True

    # Empty rejected color arrives at t=1020 ms (exact depth timestamp)
    ok2, err2 = record_color_event(
        pa.array([], type=pa.uint8()),
        {"stamp_ns": 1_020_000_000, "validity": "rejected", "reason": "camera_frame_corrupt"},
        cfg,
        color_buf,
    )
    assert ok2 is False and err2 == "camera_frame_corrupt"

    # Depth at t=1020 ms must match the failed t=1020 ms color (degraded XYZ fallback), NOT t=1000 ms ok color!
    depth_mm = pa.array([1500, 1500, 1500, 1500], type=pa.uint16())
    _, meta, val, rsn = process_depth_event(
        depth_mm,
        {"stamp_ns": 1_020_000_000, "width": 2, "height": 2},
        conv,
        hb,
        color_buf,
        last_color_error=err2,
    )
    assert val == "rejected" and rsn == "camera_frame_corrupt"
    assert meta["output_format"] == "dora_xyz"
    assert meta["valid_point_count"] == 4
    assert validate_header(meta) == []


def test_o04_tiny_positive_float32_underflow_focal_and_overflow_rays_rejected() -> None:
    # 1e-46 is positive in float64 but rounds to 0.0 in float32
    with pytest.raises(ValueError, match="float32"):
        DepthToPointCloudConfig.from_dict(
            {"width": 4, "height": 4, "fx": 1e-46, "fy": 100.0, "cx": 2.0, "cy": 2.0}
        )
    # 1e-45 (float32 subnormal) and 1e-39 overflow normalized ray coordinates to inf in float32
    for tiny_fx in (1e-45, 1e-39):
        with pytest.raises(ValueError, match="non-finite"):
            DepthToPointCloudConfig.from_dict(
                {"width": 4, "height": 4, "fx": tiny_fx, "fy": 100.0, "cx": 2.0, "cy": 2.0}
            )
    # Direct DepthToPointCloudConverter guard (bypassing from_dict) also rejects float32 underflow/overflow
    with pytest.raises(ValueError, match="float32"):
        DepthToPointCloudConverter(
            DepthToPointCloudConfig(width=4, height=4, fx=1e-46, fy=100.0, cx=2.0, cy=2.0)
        )
    with pytest.raises(ValueError, match="non-finite"):
        DepthToPointCloudConverter(
            DepthToPointCloudConfig(width=4, height=4, fx=1e-39, fy=100.0, cx=2.0, cy=2.0)
        )

    # Also test runtime overflow protection inside convert() (e.g. huge valid ray * large depth -> inf X/Y)
    cfg_ok = DepthToPointCloudConfig.from_dict(
        {
            "width": 2,
            "height": 2,
            "fx": 1e-20,
            "fy": 1e-20,
            "cx": 0.0,
            "cy": 0.0,
            "min_depth": 0.1,
            "max_depth": 1e25,
        }
    )
    conv = DepthToPointCloudConverter(cfg_ok)
    # At (v=0, u=0): u_norm=0, v_norm=0 -> (0,0,1e20) is finite; at u=1 or v=1: u_norm=1e20 * z=1e20 -> inf!
    depth = np.full((2, 2), 1e20, dtype=np.float32)
    res = conv.convert(depth)
    assert res.valid_points == 1
    assert res.nonfinite_count == 3
    assert bool(np.all(np.isfinite(res.points_xyz)))


def test_o04_nonfinite_fractional_and_oversized_metadata_dims_rejected_before_lut_alloc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import deque

    import pyarrow as pa

    from dora_depth_to_pointcloud._common import (
        HeaderBuilder,
        decode_pointcloud_xyz,
        validate_header,
    )
    from dora_depth_to_pointcloud.main import process_depth_event

    cfg = DepthToPointCloudConfig.from_dict(
        {
            "width": 2,
            "height": 2,
            "fx": 100.0,
            "fy": 100.0,
            "cx": 1.0,
            "cy": 1.0,
            "allow_metadata_intrinsics": True,
        }
    )
    conv = DepthToPointCloudConverter(cfg)
    hb = HeaderBuilder(
        source="o04_depth_to_pointcloud", default_frame_id="camera_depth_optical_frame"
    )
    depth_mm = pa.array([1500, 1500, 1500, 1500], type=pa.uint16())

    lut_calls = 0
    orig_build = DepthToPointCloudConverter._build_ray_lut

    def _counting_build(*args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        nonlocal lut_calls
        lut_calls += 1
        return orig_build(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(DepthToPointCloudConverter, "_build_ray_lut", staticmethod(_counting_build))

    # 1. Non-finite (inf, -inf, nan), fractional (2.5), boolean, and non-positive dims -> rejected (never OverflowError)
    for idx, bad_dims in enumerate(
        [
            {"width": float("inf"), "height": 2},
            {"width": float("-inf"), "height": 2},
            {"width": float("nan"), "height": 2},
            {"width": 2, "height": float("inf")},
            {"width": 2.5, "height": 2},
            {"width": 2, "height": 2.5},
            {"width": "2.5", "height": 2},
            {"width": True, "height": 2},
            {"width": 0, "height": 2},
        ]
    ):
        p_bad, m_bad, v_bad, r_bad = process_depth_event(
            depth_mm, {"stamp_ns": 1_000_000_000 + idx, **bad_dims}, conv, hb, deque()
        )
        assert v_bad == "rejected" and m_bad["validity"] == "rejected"
        assert len(p_bad) == 0 and "invalid_metadata_intrinsics" in r_bad
        assert validate_header(m_bad) == []

    # 2. Oversized valid-integer dimensions whose product mismatches payload length -> rejected BEFORE LUT alloc!
    p_big, m_big, v_big, r_big = process_depth_event(
        depth_mm,
        {"stamp_ns": 1_000_000_100, "width": 100_000, "height": 100_000},
        conv,
        hb,
        deque(),
    )
    assert v_big == "rejected" and len(p_big) == 0 and "size mismatch" in r_big
    assert validate_header(m_big) == []
    assert lut_calls == 0, "Ray LUT must never be allocated before payload length is verified"

    # 3. Follow-up valid metadata-free frame still runs cleanly using original 2x2 calibration (fx=100)
    p_ok, m_ok, v_ok, _ = process_depth_event(
        depth_mm, {"stamp_ns": 1_000_000_200}, conv, hb, deque()
    )
    assert v_ok == "ok" and m_ok["valid_point_count"] == 4 and validate_header(m_ok) == []
    assert conv.config.width == 2 and conv.config.height == 2 and conv.config.fx == 100.0
    pts, _, _ = decode_pointcloud_xyz(p_ok, m_ok)
    assert np.allclose(pts[0], [-0.015, -0.015, 1.5], atol=1e-6)

    # 4. With allow_metadata_intrinsics=False, non-finite/fractional/same-count mismatched dims are also rejected
    fixed_conv = DepthToPointCloudConverter(
        DepthToPointCloudConfig.from_dict(
            {
                "width": 4,
                "height": 4,
                "fx": 100.0,
                "fy": 100.0,
                "cx": 2.0,
                "cy": 2.0,
                "allow_metadata_intrinsics": False,
            }
        )
    )
    depth_16 = pa.array([1500] * 16, type=pa.uint16())
    for bad_fixed in (
        {"stamp_ns": 1_000_000_300, "width": float("inf"), "height": 4},
        {"stamp_ns": 1_000_000_301, "width": 4.5, "height": 4},
        {"stamp_ns": 1_000_000_302, "width": 8, "height": 2},
    ):
        pf, mf, vf, _ = process_depth_event(depth_16, bad_fixed, fixed_conv, hb, deque())
        assert vf == "rejected" and len(pf) == 0 and validate_header(mf) == []

    # 5. Error paths under dora_xyzrgb emit consistent flat dora_xyz payload + output_format/point_fields;
    #    mono8 color falls back to XYZ instead of rejecting depth; empty/all-zero upstream rejected preserved;
    #    dora_nav_xyzi reports point_fields='xyzi'.
    from dora_depth_to_pointcloud.main import record_color_event

    rgb_conv = DepthToPointCloudConverter(
        DepthToPointCloudConfig.from_dict(
            {
                "width": 2,
                "height": 2,
                "fx": 50.0,
                "fy": 50.0,
                "cx": 1.0,
                "cy": 1.0,
                "with_color": True,
                "output_format": "dora_xyzrgb",
                "allow_metadata_intrinsics": True,
            }
        )
    )
    p_err, m_err, v_err, _ = process_depth_event(
        depth_mm,
        {"stamp_ns": 1_000_000_400, "width": float("inf"), "height": 2},
        rgb_conv,
        hb,
        deque(),
    )
    assert v_err == "rejected" and not isinstance(p_err, pa.StructArray)
    assert m_err["output_format"] == "dora_xyz" and m_err["point_fields"] == "xyz"

    cbuf: deque = deque(maxlen=4)
    ok_m8, _ = record_color_event(
        pa.array([100] * 4, type=pa.uint8()),
        {"stamp_ns": 1_000_000_410, "width": 2, "height": 2, "encoding": "mono8"},
        rgb_conv.config,
        cbuf,
    )
    assert ok_m8 is False
    _, m_fb, v_fb, _ = process_depth_event(
        depth_mm, {"stamp_ns": 1_000_000_410, "width": 2, "height": 2}, rgb_conv, hb, cbuf
    )
    assert (
        v_fb == "rejected"
        and m_fb["valid_point_count"] == 4
        and m_fb["output_format"] == "dora_xyz"
    )

    _, m_ez, v_ez, r_ez = process_depth_event(
        pa.array([0, 0, 0, 0], type=pa.uint16()),
        {
            "stamp_ns": 1_000_000_420,
            "width": 2,
            "height": 2,
            "validity": "rejected",
            "reason": "upstream_zero",
        },
        conv,
        hb,
        deque(),
    )
    assert v_ez == "rejected" and r_ez == "upstream_zero" and validate_header(m_ez) == []

    nav_conv = DepthToPointCloudConverter(
        DepthToPointCloudConfig.from_dict(
            {
                "width": 2,
                "height": 2,
                "fx": 50.0,
                "fy": 50.0,
                "cx": 1.0,
                "cy": 1.0,
                "output_format": "dora_nav_xyzi",
            }
        )
    )
    _, m_nav, v_nav, _ = process_depth_event(
        depth_mm, {"stamp_ns": 1_000_000_430, "width": 2, "height": 2}, nav_conv, hb, deque()
    )
    assert (
        v_nav == "ok"
        and m_nav["point_fields"] == "xyzi"
        and m_nav["output_format"] == "dora_nav_xyzi"
    )
