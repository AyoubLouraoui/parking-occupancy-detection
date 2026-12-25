"""Phase 2: Texture (LBP) and Gradient (HOG) feature extraction using Scikit-Image."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from tqdm import tqdm


def _ensure_gray_uint8(patch: np.ndarray) -> np.ndarray:
    """Convert patch to 2D grayscale uint8 array if needed."""
    if patch.ndim == 3:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    else:
        gray = patch
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _lbp_bins(n_points: int, method: str) -> int:
    """Return histogram bin count for the chosen LBP method."""
    if method == "uniform":
        return int(n_points) + 2
    if method == "nri_uniform":
        return int(n_points) * (int(n_points) - 1) + 3
    return 1 << int(n_points)


def extract_lbp_features(patch: np.ndarray, lbp_cfg: dict[str, Any]) -> np.ndarray:
    """Extract spatial Local Binary Pattern (LBP) histograms from a parking-space crop.

    LBP encodes micro-texture patterns (smooth asphalt vs edges/windshields/metallic
    reflections of parked vehicles). Computing histograms over a spatial grid preserves
    where texture occurs inside the parking slot.
    """
    gray = _ensure_gray_uint8(patch)
    grid_x = max(1, int(lbp_cfg.get("grid_x", 2)))
    grid_y = max(1, int(lbp_cfg.get("grid_y", 2)))
    method = str(lbp_cfg.get("method", "uniform"))
    normalize = bool(lbp_cfg.get("normalize_hist", True))

    scales = [(int(lbp_cfg.get("n_points", 8)), int(lbp_cfg.get("radius", 1)))]
    for extra in lbp_cfg.get("extra_scales", []):
        if isinstance(extra, (list, tuple)) and len(extra) == 2:
            scales.append((int(extra[0]), int(extra[1])))

    h, w = gray.shape[:2]
    hist_parts: list[np.ndarray] = []

    for n_points, radius in scales:
        lbp_map = local_binary_pattern(gray, P=n_points, R=radius, method=method)
        n_bins = _lbp_bins(n_points, method)

        for gy in range(grid_y):
            y0 = (gy * h) // grid_y
            y1 = ((gy + 1) * h) // grid_y
            for gx in range(grid_x):
                x0 = (gx * w) // grid_x
                x1 = ((gx + 1) * w) // grid_x
                cell = lbp_map[y0:y1, x0:x1]
                hist, _ = np.histogram(cell.ravel(), bins=n_bins, range=(0, n_bins))
                hist = hist.astype(np.float32)
                if normalize:
                    hist /= hist.sum() + 1e-7
                hist_parts.append(hist)

    return np.concatenate(hist_parts).astype(np.float32)


def extract_hog_features(patch: np.ndarray, hog_cfg: dict[str, Any]) -> np.ndarray:
    """Extract Histogram of Oriented Gradients (HOG) features from a parking-space crop.

    HOG captures local edge orientations and object silhouettes (car roof lines,
    bumpers, windows, and wheel contours vs flat empty pavement).
    """
    gray = _ensure_gray_uint8(patch)
    orientations = int(hog_cfg.get("orientations", 9))
    pixels_per_cell = tuple(int(v) for v in hog_cfg.get("pixels_per_cell", [8, 8]))
    cells_per_block = tuple(int(v) for v in hog_cfg.get("cells_per_block", [2, 2]))
    block_norm = str(hog_cfg.get("block_norm", "L2-Hys"))
    transform_sqrt = bool(hog_cfg.get("transform_sqrt", True))

    features = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm=block_norm,
        transform_sqrt=transform_sqrt,
        feature_vector=True,
    )
    return features.astype(np.float32)


def extract_combined_features(patch: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Combine LBP texture histogram and HOG gradient descriptors into one feature vector."""
    feat_cfg = config.get("features", {})
    lbp_cfg = feat_cfg.get("lbp", {})
    hog_cfg = feat_cfg.get("hog", {})

    parts: list[np.ndarray] = []
    if lbp_cfg.get("enabled", True):
        parts.append(extract_lbp_features(patch, lbp_cfg))
    if hog_cfg.get("enabled", True):
        parts.append(extract_hog_features(patch, hog_cfg))

    if not parts:
        raise ValueError("At least one of LBP or HOG feature extractors must be enabled.")

    return np.concatenate(parts).astype(np.float32)


def extract_features_batch(
    patches: list[np.ndarray],
    config: dict[str, Any],
    show_progress: bool = False,
) -> np.ndarray:
    """Extract combined LBP + HOG feature matrix of shape (N, D) from a list of patches."""
    if not patches:
        return np.empty((0, 0), dtype=np.float32)

    iterator = tqdm(patches, desc="Extracting LBP+HOG features", unit="patch") if show_progress else patches
    vectors = [extract_combined_features(patch, config) for patch in iterator]
    return np.vstack(vectors).astype(np.float32)


def get_feature_dimensions(config: dict[str, Any]) -> dict[str, int]:
    """Compute exact LBP, HOG, and combined feature dimensions for the current config."""
    patch_w, patch_h = config.get("preprocessing", {}).get("patch_size", [64, 64])
    dummy = np.zeros((int(patch_h), int(patch_w)), dtype=np.uint8)
    feat_cfg = config.get("features", {})
    lbp_cfg = feat_cfg.get("lbp", {})
    hog_cfg = feat_cfg.get("hog", {})

    lbp_dim = int(extract_lbp_features(dummy, lbp_cfg).shape[0]) if lbp_cfg.get("enabled", True) else 0
    hog_dim = int(extract_hog_features(dummy, hog_cfg).shape[0]) if hog_cfg.get("enabled", True) else 0
    return {
        "lbp_dim": lbp_dim,
        "hog_dim": hog_dim,
        "total_dim": lbp_dim + hog_dim,
    }
