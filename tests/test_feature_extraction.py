"""Unit tests for Phase 2 LBP and HOG feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from src.feature_extraction import (
    extract_combined_features,
    extract_features_batch,
    extract_hog_features,
    extract_lbp_features,
    get_feature_dimensions,
)


def _feature_config() -> dict:
    return {
        "preprocessing": {"patch_size": [64, 64]},
        "features": {
            "lbp": {
                "enabled": True,
                "radius": 1,
                "n_points": 8,
                "method": "uniform",
                "grid_x": 2,
                "grid_y": 2,
                "normalize_hist": True,
                "extra_scales": [],
            },
            "hog": {
                "enabled": True,
                "orientations": 9,
                "pixels_per_cell": [8, 8],
                "cells_per_block": [2, 2],
                "block_norm": "L2-Hys",
                "transform_sqrt": True,
            },
        },
    }


def test_lbp_histogram_normalized_and_dimension() -> None:
    cfg = _feature_config()
    patch = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
    lbp_vec = extract_lbp_features(patch, cfg["features"]["lbp"])
    # 2x2 spatial grid * (8 + 2) uniform bins = 40
    assert lbp_vec.shape == (40,)
    assert lbp_vec.dtype == np.float32
    # Each of the 4 cells sums to ~1.0, so total sum is ~4.0
    assert np.isclose(lbp_vec.sum(), 4.0, atol=1e-4)


def test_hog_and_combined_dimensions() -> None:
    cfg = _feature_config()
    dims = get_feature_dimensions(cfg)
    patch = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

    hog_vec = extract_hog_features(patch, cfg["features"]["hog"])
    combined = extract_combined_features(patch, cfg)

    assert hog_vec.shape == (dims["hog_dim"],)
    assert combined.shape == (dims["total_dim"],)
    assert dims["total_dim"] == dims["lbp_dim"] + dims["hog_dim"]


def test_extract_features_batch() -> None:
    cfg = _feature_config()
    patches = [np.random.randint(0, 255, (64, 64), dtype=np.uint8) for _ in range(5)]
    mat = extract_features_batch(patches, cfg)
    assert mat.shape == (5, get_feature_dimensions(cfg)["total_dim"])


def test_disabled_all_features_raises() -> None:
    cfg = _feature_config()
    cfg["features"]["lbp"]["enabled"] = False
    cfg["features"]["hog"]["enabled"] = False
    patch = np.zeros((64, 64), dtype=np.uint8)
    with pytest.raises(ValueError):
        extract_combined_features(patch, cfg)
