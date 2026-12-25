"""Unit tests for Phase 1 preprocessing module."""

from __future__ import annotations

import numpy as np
import pytest

from src.parking_space_detection import ParkingSpace
from src.preprocessing import preprocess_parking_lot_image, preprocess_patch, resize_image_and_spaces


def _base_config() -> dict:
    return {
        "preprocessing": {
            "target_image_size": None,
            "patch_size": [64, 64],
            "crop_mode": "rotated",
            "use_grayscale": True,
            "apply_clahe": True,
            "clahe_clip_limit": 2.0,
            "clahe_tile_grid_size": [8, 8],
            "apply_gaussian_blur": True,
            "gaussian_kernel_size": [3, 3],
        }
    }


def test_preprocess_patch_shape_and_dtype() -> None:
    cfg = _base_config()
    patch = np.random.randint(0, 255, (90, 50, 3), dtype=np.uint8)
    out = preprocess_patch(patch, cfg)
    assert out.shape == (64, 64)
    assert out.dtype == np.uint8


def test_preprocess_patch_empty_raises() -> None:
    with pytest.raises(ValueError):
        preprocess_patch(np.empty((0, 0, 3), dtype=np.uint8), _base_config())


def test_resize_image_and_spaces_scales_coordinates() -> None:
    img = np.zeros((400, 800, 3), dtype=np.uint8)
    spaces = [ParkingSpace(space_id=1, bbox=(200, 100, 80, 120))]
    resized, scaled = resize_image_and_spaces(img, spaces, target_size=(400, 200))
    assert resized.shape[:2] == (200, 400)
    assert scaled[0].bbox == (100, 50, 40, 60)


def test_preprocess_parking_lot_image_returns_patches() -> None:
    cfg = _base_config()
    img = np.random.randint(0, 255, (300, 500, 3), dtype=np.uint8)
    spaces = [
        ParkingSpace(space_id=1, bbox=(20, 20, 60, 90)),
        ParkingSpace(space_id=2, bbox=(120, 20, 60, 90)),
    ]
    proc_img, proc_spaces, patches = preprocess_parking_lot_image(img, spaces, cfg)
    assert proc_img.shape[:2] == (300, 500)
    assert len(proc_spaces) == 2
    assert len(patches) == 2
    assert all(p.shape == (64, 64) for p in patches)
